import torch
from torch import nn
from torch.cuda.amp import autocast, GradScaler
from torch.utils.data import DataLoader
from loader import *

from models.WGVM_UNet import WGVM_UNet
from engine import *
import os
import sys
from copy import deepcopy # <--- 1. 导入 deepcopy

os.environ["CUDA_VISIBLE_DEVICES"] = "0" # "0, 1, 2, 3"

from utils import *
from configs.config_setting import setting_config

import warnings
warnings.filterwarnings("ignore")

# ==================== ⬇️ 1. 在这里添加新类 ⬇️ ====================

class DeepSupervisionLoss(nn.Module):
    """
    (🚀 你的新损失函数包装器 - 5 输出版本)
    一个用于计算5个输出的深度监督损失的智能包装器。
    
    - 在训练时 (model.train()), 它接收 5 个输出并计算加权损失。
    - 在验证时 (model.eval()), 它接收 1 个输出并计算标准损失。
    """
    def __init__(self, base_loss, weights=[1.0, 0.4, 0.4, 0.2, 0.2]):
        """
        :param base_loss: 你的基础损失函数实例 (例如 DiceLoss())
        :param weights: 对应 (out_0, out_1, out_2, out_3, out_4) 的权重
        """
        super(DeepSupervisionLoss, self).__init__()
        if len(weights) != 5:
            raise ValueError(f"权重列表必须有 5 个元素，但收到了 {len(weights)} 个")
            
        self.base_loss = base_loss
        self.weights = weights
        print(f"[Loss] 启用 5 输出深度监督: weights={weights}")

    def forward(self, outputs, masks):
        
        if isinstance(outputs, tuple):
            # --- 训练模式 (model.train() -> 5 个输出) ---
            # outputs 是一个元组 (out_0, out_1, out_2, out_3, out_4)
            
            if len(outputs) != 5:
                 raise ValueError(f"模型应返回 5 个输出，但收到了 {len(outputs)} 个")
            
            # 1. 计算五个尺度的损失
            loss_0 = self.base_loss(outputs[0], masks) # 主损失
            loss_1 = self.base_loss(outputs[1], masks) # H/4
            loss_2 = self.base_loss(outputs[2], masks) # H/8
            loss_3 = self.base_loss(outputs[3], masks) # H/16
            loss_4 = self.base_loss(outputs[4], masks) # H/32
            
            # 2. 应用权重并求和
            total_loss = (self.weights[0] * loss_0 + 
                          self.weights[1] * loss_1 + 
                          self.weights[2] * loss_2 +
                          self.weights[3] * loss_3 +
                          self.weights[4] * loss_4)
            
            return total_loss
        
        else:
            # --- 验证/测试模式 (model.eval() -> 1 个输出) ---
            # outputs 是单个张量 (out_0)
            return self.base_loss(outputs, masks)

# ==================== ⬆️ 新类添加完毕 ⬆️ ====================


def main(config):

    print('#----------Creating logger----------#')
    sys.path.append(config.work_dir + '/')
    log_dir = os.path.join(config.work_dir, 'log')
    checkpoint_dir = os.path.join(config.work_dir, 'checkpoints')
    resume_model = os.path.join(checkpoint_dir, 'latest.pth')
    outputs = os.path.join(config.work_dir, 'outputs')
    if not os.path.exists(checkpoint_dir):
        os.makedirs(checkpoint_dir)
    if not os.path.exists(outputs):
        os.makedirs(outputs)

    global logger
    logger = get_logger('train', log_dir)

    log_config_info(config, logger)


    print('#----------GPU init----------#')
    set_seed(config.seed)
    gpu_ids = [0]# [0, 1, 2, 3]
    torch.cuda.empty_cache()


    print('#----------Preparing dataset----------#')
    train_dataset = isic_loader(path_Data = config.data_path, train = True)
    train_loader = DataLoader(train_dataset,
                                batch_size=config.batch_size, 
                                shuffle=True,
                                pin_memory=True,
                                num_workers=config.num_workers)
    val_dataset = isic_loader(path_Data = config.data_path, train = False)
    val_loader = DataLoader(val_dataset,
                                batch_size=1,
                                shuffle=False,
                                pin_memory=True, 
                                num_workers=config.num_workers,
                                drop_last=True)
    test_dataset = isic_loader(path_Data = config.data_path, train = False, Test = True)
    test_loader = DataLoader(test_dataset,
                                batch_size=1,
                                shuffle=False,
                                pin_memory=True, 
                                num_workers=config.num_workers,
                                drop_last=True)


    print('#----------Prepareing Models----------#')
    model_cfg = config.model_config
    model = WGVM_UNet(num_classes=model_cfg['num_classes'], 
                               input_channels=model_cfg['input_channels'], 
                               c_list=model_cfg['c_list'], 
                               split_att=model_cfg['split_att'], 
                               bridge=model_cfg['bridge'],)
    

    # ==================== ⬇️ (这部分 thop 代码保持不变) ⬇️ ====================
    print('#----------Calculating FLOPs and Params----------#')
    if hasattr(config, 'input_size_h'): 
        try:
            model_for_thop = deepcopy(model)
            model_for_thop = model_for_thop.cuda()
            cal_params_flops(model_for_thop, config.input_size_h, logger)
            del model_for_thop
            torch.cuda.empty_cache()
        except Exception as e:
            logger.warning(f"使用 thop 计算 FLOPs/Params 失败: {e}")
            logger.warning("仅回退到计算可训练参数...")
            total = sum(p.numel() for p in model.parameters() if p.requires_grad)
            logger.info(f'Total trainable params: {total/1.e6:.4f}M')
    else:
        logger.warning("在 config 中未找到 'input_size_h'，跳过 FLOPs 计算。")
        total = sum(p.numel() for p in model.parameters() if p.requires_grad)
        logger.info(f'Total trainable params: {total/1.e6:.4f}M')
    # ==================== ⬆️ thop 代码块结束 ⬆️ ====================

    
    model = torch.nn.DataParallel(model.cuda(), device_ids=gpu_ids, output_device=gpu_ids[0])


    print('#----------Prepareing loss, opt, sch and amp----------#')
    # ==================== ⬇️ 2. 修改这里的代码 ⬇️ ====================
    
    # 1. (原始代码) 获取你的基础损失函数 (例如 DiceLoss)
    #    我们假设 config.criterion 是你原始的损失函数实例
    base_criterion = config.criterion

    # 2. (新代码) 将基础损失函数包装到 DeepSupervisionLoss 中
    #    (权重 1.0, 0.4, 0.4, 0.2, 0.2 是一个合理的开始)
    weights = [1.0, 0.4, 0.4, 0.2, 0.2] 
    criterion = DeepSupervisionLoss(base_criterion, weights=weights)
    
    # (!!!) 其他代码不变
    optimizer = get_optimizer(config, model)
    scheduler = get_scheduler(config, optimizer)
    scaler = GradScaler()
    # ==================== ⬆️ 修改完毕 ⬆️ ====================


    print('#----------Set other params----------#')
    min_loss = 999
    start_epoch = 1
    min_epoch = 1


    if os.path.exists(resume_model):
        print('#----------Resume Model and Other params----------#')
        checkpoint = torch.load(resume_model, map_location=torch.device('cpu'))
        model.module.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        saved_epoch = checkpoint['epoch']
        start_epoch += saved_epoch
        min_loss, min_epoch, loss = checkpoint['min_loss'], checkpoint['min_epoch'], checkpoint['loss']

        log_info = f'resuming model from {resume_model}. resume_epoch: {saved_epoch}, min_loss: {min_loss:.4f}, min_epoch: {min_epoch}, loss: {loss:.4f}'
        logger.info(log_info)


    print('#----------Training----------#')
    for epoch in range(start_epoch, config.epochs + 1):

        torch.cuda.empty_cache()

        # (!!!) 这里不需要改动
        # train_one_epoch 会调用 model(images)，返回 5 个输出 (tuple)
        # 然后调用 criterion(outputs, masks)，DeepSupervisionLoss 会自动处理 tuple
        train_one_epoch(
            train_loader,
            model,
            criterion,
            optimizer,
            scheduler,
            epoch,
            logger,
            config,
            scaler=scaler
        )
        
        # (!!!) 这里也不需要改动
        # val_one_epoch 会调用 model.eval()
        # model(images) 会返回 1 个输出 (tensor)
        # criterion(output, masks) 会自动处理 tensor
        loss = val_one_epoch(
                val_loader,
                model,
                criterion,
                epoch,
                logger,
                config
            )


        if loss < min_loss:
            torch.save(model.module.state_dict(), os.path.join(checkpoint_dir, 'best.pth'))
            min_loss = loss
            min_epoch = epoch

        torch.save(
            {
                'epoch': epoch,
                'min_loss': min_loss,
                'min_epoch': min_epoch,
                'loss': loss,
                'model_state_dict': model.module.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
            }, os.path.join(checkpoint_dir, 'latest.pth')) 

    if os.path.exists(os.path.join(checkpoint_dir, 'best.pth')):
        print('#----------Testing----------#')
        best_weight = torch.load(config.work_dir + 'checkpoints/best.pth', map_location=torch.device('cpu'))
        model.module.load_state_dict(best_weight)
        
        # (!!!) 这里也不需要改动
        # test_one_epoch 也会在 model.eval() 模式下调用
        loss = test_one_epoch(
                test_loader,
                model,
                criterion,
                logger,
                config,
            )
        os.rename(
            os.path.join(checkpoint_dir, 'best.pth'),
            os.path.join(checkpoint_dir, f'best-epoch{min_epoch}-loss{min_loss:.4f}.pth')
        )      


if __name__ == '__main__':
    config = setting_config
    main(config)
