import torch
import numpy as np
import matplotlib.pyplot as plt
from transformers import AutoModelForCausalLM
import timesfm
from iotdb.Session import Session
from iotdb.utils.RowRecord import RowRecord
import os
import accelerate
from sklearn.metrics import mean_squared_error, mean_absolute_error


# 数据库连接配置
ip = "10.10.61.206"
port_ = "30667"
username_ = "root"
password_ = "root"
results_dir = "model_comparison_results"

def fetch_liquid_level_data():
    """获取并清洗液位数据"""
    session = Session(ip, port_, username_, password_, 
                     fetch_size=1024, zone_id="UTC+8", enable_redirection=True)
    data_list = []
    try:
        session.open(False)
        print("数据库连接成功")
        sql = "select CAST(liquid_level as float) from root.thingmodel_edgex.三采区水泵房_液位计2号 limit 1000"
        with session.execute_statement(sql) as session_data_set:
            column_names = session_data_set.get_column_names()
            print(f"查询列名: {column_names}")
            while session_data_set.has_next():
                row = session_data_set.next()
                fields = row.get_fields()
                liquid_level = fields[0]
                val = liquid_level.get_float_value()
                data_list.append(val)
        print(f"成功获取 {len(data_list)} 条液位数据")
        data_array = np.array(data_list)
        data_array = data_array[(data_array > -100) & (data_array < 1000)]
        print(f"清洗后剩余 {len(data_array)} 条有效数据")
        return data_array
    except Exception as e:
        print(f"数据库操作出错: {str(e)}")
        return None
    finally:
        if session:
            session.close()
            print("数据库连接已关闭")

def load_timesfm_model():
    """加载TimesFM模型"""
    print("加载TimesFM模型...")
    try:
        model = timesfm.TimesFM_2p5_200M_torch()
        model.load_checkpoint()
        model.compile(
            timesfm.ForecastConfig(
                max_context=1024,
                max_horizon=256,
                normalize_inputs=True,
                use_continuous_quantile_head=True,
                force_flip_invariance=True,
                infer_is_positive=True,
                fix_quantile_crossing=True,
            )
        )
        print("TimesFM模型加载成功")
        return model
    except Exception as e:
        print(f"TimesFM模型加载失败: {str(e)}")
        return None

def load_sundial_model(local_model_path):
    """加载Sundial模型"""
    try:
        print(f"加载Sundial模型: {local_model_path}")
        device = torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")
        model = AutoModelForCausalLM.from_pretrained(
            local_model_path,
            trust_remote_code=True,
            device_map={"": 0} if torch.cuda.is_available() else "cpu",
            low_cpu_mem_usage=True
        )
        print(f"Sundial模型加载成功，使用设备: {device}")
        return model, device
    except Exception as e:
        print(f"Sundial模型加载失败: {str(e)}")
        return None, torch.device("cpu")

def timesfm_forecast(model, data, horizon=100):
    """使用TimesFM进行预测"""
    if model is None or data is None:
        return None, None
    print(f"TimesFM预测未来{horizon}个时间步...")
    try:
        point_forecast, quantile_forecast = model.forecast(
            horizon=horizon,
            inputs=[data]
        )
        print(f"TimesFM预测完成，点预测形状: {point_forecast.shape}")
        print(f"分位数预测形状: {quantile_forecast.shape}")
        return point_forecast, quantile_forecast
    except Exception as e:
        print(f"TimesFM预测出错: {str(e)}")
        return None, None

def sundial_forecast(model, device, data, forecast_length=100, num_samples=50):
    """使用Sundial进行预测"""
    if model is None or data is None:
        return None, None
    print(f"Sundial生成{num_samples}个样本，预测未来{forecast_length}个时间步...")
    try:
        seqs = torch.tensor(data, dtype=torch.float32).unsqueeze(0).to(device)
        output = model.generate(
            seqs, 
            max_new_tokens=forecast_length, 
            num_samples=num_samples
        )
        predictions = output.cpu().numpy()
        
        # 调整维度
        if predictions.ndim == 3:
            predictions = predictions.squeeze(0)
        if predictions.shape[0] == 1:
            predictions = predictions.transpose(1, 0)
        if predictions.shape != (num_samples, forecast_length):
            predictions = predictions.reshape(num_samples, forecast_length)
        
        print(f"Sundial预测完成，形状: {predictions.shape}")
        return predictions, predictions.mean(axis=0)
    except Exception as e:
        print(f"Sundial预测出错: {str(e)}")
        return None, None

def calculate_metrics(actual, forecast):
    """计算预测评估指标"""
    if len(actual) != len(forecast):
        forecast = forecast[:len(actual)]
    metrics = {
        'MSE': mean_squared_error(actual, forecast),
        'MAE': mean_absolute_error(actual, forecast),
        'RMSE': np.sqrt(mean_squared_error(actual, forecast)),
        'MAPE': np.mean(np.abs((actual - forecast) / actual)) * 100 if np.mean(actual) != 0 else float('inf')
    }
    return metrics

def plot_model_comparison(historical_data, timesfm_point, timesfm_quantile, 
                         sundial_predictions, sundial_mean, forecast_length):
    """绘制双模型预测对比图（修复维度不匹配问题）"""
    os.makedirs(results_dir, exist_ok=True)
    lookback_length = len(historical_data)
    
    # 颜色方案
    colors = {
        'historical': '#2ca02c',
        'timesfm_point': '#1f77b4',
        'timesfm_ci': '#aec7e8',
        'sundial_mean': '#ff7f0e',
        'sundial_samples': '#dddddd',
        'divider': 'gray'
    }
    
    # 准备数据（确保x和y长度一致）
    hist_steps = np.arange(lookback_length)
    # 预测步骤从历史数据的最后一个点开始，长度严格等于预测长度
    forecast_steps = np.arange(lookback_length, lookback_length + forecast_length)
    
    # 创建图表
    fig, ax = plt.subplots(figsize=(18, 10), dpi=300)
    fig.suptitle('TimesFM与Sundial模型液位预测对比', fontsize=18, y=0.95)
    
    # 绘制历史数据
    ax.plot(hist_steps, historical_data, '-', color=colors['historical'], 
            linewidth=2.5, label='历史液位数据')
    
    # 绘制TimesFM预测
    if timesfm_point is not None:
        tf_pf = timesfm_point[0]
        tf_qf = timesfm_quantile[0]
        
        # 确保TimesFM预测长度匹配
        if len(tf_pf) > forecast_length:
            tf_pf = tf_pf[:forecast_length]
            tf_qf = tf_qf[:forecast_length]
        elif len(tf_pf) < forecast_length:
            forecast_length = len(tf_pf)
            forecast_steps = forecast_steps[:forecast_length]
        
        # TimesFM置信区间
        tf_lower_wide = tf_qf[:, 0]
        tf_upper_wide = tf_qf[:, -1]
        tf_lower_narrow = tf_qf[:, 2]
        tf_upper_narrow = tf_qf[:, 7]
        
        ax.fill_between(forecast_steps, tf_lower_wide, tf_upper_wide, 
                        color=colors['timesfm_ci'], alpha=0.3, 
                        label='TimesFM 10%-90% 置信区间')
        ax.fill_between(forecast_steps, tf_lower_narrow, tf_upper_narrow, 
                        color=colors['timesfm_ci'], alpha=0.5)
        
        # TimesFM点预测
        ax.plot(forecast_steps, tf_pf, 'o-', color=colors['timesfm_point'], 
                linewidth=2, label='TimesFM 点预测')
    
    # 绘制Sundial预测（关键修复：确保y长度与x匹配）
    if sundial_predictions is not None and sundial_mean is not None:
        # 修复：仅使用预测部分，不包含历史最后一个点
        sundial_mean_plot = sundial_mean[:forecast_length]  # 确保长度匹配
        
        # 确保样本预测长度正确
        sundial_predictions_plot = sundial_predictions[:, :forecast_length]
        
        # Sundial样本预测
        for i in range(sundial_predictions_plot.shape[0]):
            ax.plot(forecast_steps, sundial_predictions_plot[i],  # 直接使用预测值，不拼接历史点
                    color=colors['sundial_samples'], linewidth=0.8, alpha=0.5)
        
        # Sundial均值预测
        ax.plot(forecast_steps, sundial_mean_plot,  # 使用修正后的长度
                's-', color=colors['sundial_mean'], linewidth=2, 
                label='Sundial 均值预测')
    
    # 添加分隔线（历史与预测的分界）
    ax.axvline(x=lookback_length-1, color=colors['divider'], 
               linestyle='--', alpha=0.7, label='预测起始点')
    
    # 打印调试信息确认长度
    print(f"调试: 预测步骤长度 = {len(forecast_steps)}")
    if timesfm_point is not None:
        print(f"调试: TimesFM预测长度 = {len(tf_pf)}")
    if sundial_mean is not None:
        print(f"调试: Sundial预测长度 = {len(sundial_mean_plot)}")
    
    # 设置图表属性
    ax.set_title('双模型预测结果对比', fontsize=16)
    ax.set_xlabel('时间步', fontsize=14)
    ax.set_ylabel('液位值', fontsize=14)
    ax.grid(True, linestyle='--', alpha=0.6)
    ax.legend(loc='best', fontsize=12)
    
    # 自适应x轴标签
    if len(forecast_steps) > 50:
        ax.set_xticks(np.linspace(hist_steps[0], forecast_steps[-1], 10, dtype=int))
    
    # 保存并显示
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(f"{results_dir}/model_comparison.png", bbox_inches='tight', dpi=300)
    plt.show()

def plot_individual_predictions(historical_data, timesfm_point, timesfm_quantile, 
                               sundial_mean, model_names, forecast_length):
    """绘制单个模型预测详情图（修复维度问题）"""
    os.makedirs(results_dir, exist_ok=True)
    lookback_length = len(historical_data)
    forecast_steps = np.arange(lookback_length, lookback_length + forecast_length)
    
    # 创建2x1子图
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(18, 14), dpi=300)
    fig.suptitle('模型预测详情对比', fontsize=18, y=0.95)
    
    # 颜色方案
    tf_colors = {
        'historical': '#2ca02c',
        'point': '#1f77b4',
        'ci': '#aec7e8'
    }
    sd_colors = {
        'historical': '#2ca02c',
        'mean': '#ff7f0e'
    }
    
    # 绘制TimesFM预测（上子图）
    if timesfm_point is not None:
        tf_pf = timesfm_point[0]
        tf_qf = timesfm_quantile[0]
        
        # 确保长度匹配
        if len(tf_pf) > forecast_length:
            tf_pf = tf_pf[:forecast_length]
            tf_qf = tf_qf[:forecast_length]
        
        # 历史数据
        ax1.plot(np.arange(lookback_length), historical_data, '-', 
                color=tf_colors['historical'], linewidth=2.5, label='历史数据')
        
        # 置信区间
        tf_lower_wide = tf_qf[:, 0]
        tf_upper_wide = tf_qf[:, -1]
        tf_lower_narrow = tf_qf[:, 2]
        tf_upper_narrow = tf_qf[:, 7]
        
        ax1.fill_between(forecast_steps, tf_lower_wide, tf_upper_wide, 
                        color=tf_colors['ci'], alpha=0.3, label='10%-90% 置信区间')
        ax1.fill_between(forecast_steps, tf_lower_narrow, tf_upper_narrow, 
                        color=tf_colors['ci'], alpha=0.5)
        
        # 点预测
        ax1.plot(forecast_steps, tf_pf, 'o-', color=tf_colors['point'], 
                linewidth=2, label='点预测')
        
        ax1.set_title(f'{model_names[0]}预测详情', fontsize=16)
        ax1.set_ylabel('液位值', fontsize=14)
        ax1.grid(True, linestyle='--', alpha=0.6)
        ax1.legend(loc='best', fontsize=12)
    
    # 绘制Sundial预测（下子图）
    if sundial_mean is not None:
        # 确保长度匹配
        sundial_mean_plot = sundial_mean[:forecast_length]
        
        # 历史数据
        ax2.plot(np.arange(lookback_length), historical_data, '-', 
                color=sd_colors['historical'], linewidth=2.5, label='历史数据')
        
        # 均值预测（不拼接历史点，直接从预测起始点开始）
        ax2.plot(forecast_steps, sundial_mean_plot, 
                's-', color=sd_colors['mean'], linewidth=2, label='均值预测')
        
        ax2.set_title(f'{model_names[1]}预测详情', fontsize=16)
        ax2.set_xlabel('时间步', fontsize=14)
        ax2.set_ylabel('液位值', fontsize=14)
        ax2.grid(True, linestyle='--', alpha=0.6)
        ax2.legend(loc='best', fontsize=12)
    
    # 统一添加分隔线
    split_x = lookback_length - 1
    if timesfm_point is not None:
        ax1.axvline(x=split_x, color='gray', linestyle='--', alpha=0.7)
    if sundial_mean is not None:
        ax2.axvline(x=split_x, color='gray', linestyle='--', alpha=0.7)
    
    # 保存并显示
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(f"{results_dir}/model_details.png", bbox_inches='tight', dpi=300)
    plt.show()

def save_model_metrics(timesfm_metrics, sundial_metrics):
    """保存模型评估指标"""
    os.makedirs(results_dir, exist_ok=True)
    with open(f"{results_dir}/model_metrics.txt", 'w', encoding='utf-8') as f:
        f.write("模型评估指标对比:\n\n")
        
        if timesfm_metrics:
            f.write("===== TimesFM模型 =====" + "\n")
            for metric, value in timesfm_metrics.items():
                f.write(f"{metric}: {value:.6f}\n")
            f.write("\n")
        
        if sundial_metrics:
            f.write("===== Sundial模型 =====" + "\n")
            for metric, value in sundial_metrics.items():
                f.write(f"{metric}: {value:.6f}\n")
    
    print(f"模型评估指标已保存至 {results_dir}/model_metrics.txt")

def main():
    # 1. 获取数据
    data = fetch_liquid_level_data()
    if data is None or len(data) < 100:
        print("数据不足，无法进行有效预测")
        return
    
    # 2. 加载模型
    timesfm_model = load_timesfm_model()
    sundial_model, sundial_device = load_sundial_model('./models/sundial')
    
    # 3. 执行预测
    horizon = 100
    timesfm_point, timesfm_quantile = timesfm_forecast(timesfm_model, data, horizon)
    
    sundial_predictions, sundial_mean = sundial_forecast(
        sundial_model, sundial_device, data, forecast_length=horizon, num_samples=10
    )
    
    # 4. 评估模型
    if len(data) > horizon:
        validation_data = data[-horizon:]
        timesfm_metrics = calculate_metrics(validation_data, timesfm_point[0][:len(validation_data)]) if timesfm_point is not None else None
        sundial_metrics = calculate_metrics(validation_data, sundial_mean[:len(validation_data)]) if sundial_mean is not None else None
        
        # 打印评估指标
        if timesfm_metrics:
            print("\nTimesFM模型评估指标:")
            for metric, value in timesfm_metrics.items():
                print(f"{metric}: {value:.6f}")
        
        if sundial_metrics:
            print("\nSundial模型评估指标:")
            for metric, value in sundial_metrics.items():
                print(f"{metric}: {value:.6f}")
        
        # 保存指标
        save_model_metrics(timesfm_metrics, sundial_metrics)
    else:
        timesfm_metrics = None
        sundial_metrics = None
        print("数据量不足，无法完成完整评估")
    
    # 5. 可视化对比
    plot_model_comparison(data, timesfm_point, timesfm_quantile, 
                         sundial_predictions, sundial_mean, horizon)
    
    plot_individual_predictions(data, timesfm_point, timesfm_quantile, 
                              sundial_mean, ["TimesFM", "Sundial"], horizon)

if __name__ == "__main__":
    main()

