"""模型层：上游推理代码 + 本地适配层 + 权重。

    model/airfm/    从 AeroWF 裁剪的推理闭包（改了就用原样，不改上游代码）
    model/…         本地适配层：数据契约、风险规则、预测器
    model/airfm/weights/  forecast.pth / risk.pth / bounds.json
"""
