from agently import Agently
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
import numpy as np
import os

# 内存：用于多轮对话中持久化存储数据和模型
memory = {}

# --- 1. 全局配置 (源码确认的正确路径) ---
Agently.set_settings("plugins.ModelRequester.OpenAICompatible.base_url", "your base_url")
Agently.set_settings("plugins.ModelRequester.OpenAICompatible.auth", {
    "api_key": "your api_key",
})
Agently.set_settings("plugins.ModelRequester.OpenAICompatible.model", "your model") 


# --- 2. 创建 Agent ---
agent = Agently.create_agent()

# 开启 Agently 内置工具调用循环 (Function Call)
# 它会自动将工具 Schema 传给 OpenAICompatible 接口
agent.set_tool_loop(enabled=True)

# --- 3. 定义工具函数 ---

# 默认数据路径
DEFAULT_DATA_PATH = "./data/data.csv"

def _ensure_df():
    """保证数据加载"""
    if "df" not in memory:
        load_csv(DEFAULT_DATA_PATH)
    return memory.get("df")

def load_csv(path=None):
    """加载 CSV 数据集供分析使用"""
    actual_path = str(path).strip() if path else DEFAULT_DATA_PATH
    try:
        df = pd.read_csv(actual_path)
        memory["df"] = df
        return f"数据集加载成功，包含列: {', '.join(df.columns)}"
    except Exception as e:
        return f"加载失败: {str(e)}"

def get_data_summary():
    """获取数据集统计摘要，含均值、标准差、极大极小值等"""
    df = _ensure_df()
    return df.describe().to_dict()

def histogram(column: str):
    """绘制指定列的直方图并保存为图片"""
    df = _ensure_df()
    if column not in df.columns: return f"列 {column} 不存在"
    
    # 强制使用 Agg 后端（无界面模式），解决线程安全问题
    import matplotlib
    matplotlib.use('Agg') 
    import matplotlib.pyplot as plt

    plt.figure(figsize=(10, 6))
    df[column].hist(bins=20, color='skyblue', edgecolor='black')
    plt.title(f"Distribution of {column}")
    plt.grid(axis='y', alpha=0.75)
    
    # 保存到当前目录的 plots 文件夹
    import os
    if not os.path.exists("plots"): os.makedirs("plots")
    file_path = f"plots/{column}_dist.png"
    plt.savefig(file_path)
    plt.close() # 释放内存
    
    return f"已成功绘制 {column} 的分布直方图，图片已保存至本地路径: {os.path.abspath(file_path)}"

def train_model():
    """训练 LogisticRegression 模型预测 Survived 并返回准确率"""
    df = _ensure_df()
    X = df.select_dtypes(include=[np.number]).drop(columns=["Survived"], errors='ignore').fillna(0)
    y = df["Survived"]
    from sklearn.model_selection import train_test_split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)
    from sklearn.linear_model import LogisticRegression
    model = LogisticRegression(max_iter=1000)
    model.fit(X_train, y_train)
    from sklearn.metrics import accuracy_score
    acc = accuracy_score(y_test, model.predict(X_test))
    memory["model"] = model
    memory["features"] = X.columns.tolist()
    return {"status": "训练完成", "accuracy": acc, "features": X.columns.tolist()}

def predict_survival(Pclass: int, Age: float, Fare: float, SibSp: int, Parch: int):
    """根据乘客信息预测生还。必须在训练模型后使用。"""
    if "model" not in memory:
        train_model()
    model = memory["model"]
    features = memory["features"]
    import pandas as pd
    passenger_dict = {"PassengerId": 0, "Pclass": Pclass, "Age": Age, "Fare": Fare, "SibSp": SibSp, "Parch": Parch}
    row = pd.DataFrame([passenger_dict], columns=features)
    pred = model.predict(row)[0]
    proba = model.predict_proba(row)[0]
    return {"prediction": "生还" if pred==1 else "未生还", "probability": float(proba[1])}

# --- 5. 设定指示 (核心：告知现状) ---
agent.instruct("""
你是一个专业的数据科学家，正在分析 Titanic 乘客生还数据集。

## 重要背景
1. **数据已就绪**：数据集（titanic_cleaned.csv）已经由系统在启动时预加载到内存中。
2. **无需重复加载**：除非用户要求加载“新的”或“其他的”CSV文件，否则你**严禁**调用 `load_csv`。
3. **分析流程**：
   - 统计/摘要需求 -> 直接调用 `get_data_summary()`。
   - 绘图需求 -> 直接调用 `histogram(column=...)`。
   - 预测需求 -> 必须先调用 `train_model()`，然后调用 `predict_survival(...)`。

## 回答准则
- 获得工具结果后，请基于数据给出深入的中文分析。
- 解释数字背后的含义（例如：票价的标准差大意味着贫富差距巨大）。
- 禁止显示 Python 代码。
- 始终保持专业、严谨的分析师口吻。
""")

# --- 4. 注册工具 (优化描述) ---
agent.register_tool(
    name="load_csv", 
    desc="【慎用】加载一个新的 CSV 文件。系统启动时已加载默认数据，通常不需要调用此工具。", 
    kwargs={"path": ("str", "要加载的 CSV 文件绝对路径")}, 
    func=load_csv
)
agent.register_tool(
    name="get_data_summary", 
    desc="获取当前已加载数据集的数值统计摘要（均值、标准差、极值等）。", 
    kwargs={}, 
    func=get_data_summary
)
agent.register_tool(
    name="histogram", 
    desc="为指定列绘制直方图。可选列名：Survived, Age, Fare, Pclass, SibSp, Parch。", 
    kwargs={"column": ("str", "列名")}, 
    func=histogram
)
agent.register_tool(
    name="train_model", 
    desc="训练逻辑回归预测模型。在进行 predict_survival 之前必须先执行此操作。", 
    kwargs={}, 
    func=train_model
)
agent.register_tool(
    name="predict_survival", 
    desc="预测特定乘客的生还概率。参数必须完整提供。", 
    kwargs={
        "Pclass": ("int", "客舱等级 (1, 2, 3)"), 
        "Age": ("float", "乘客年龄"), 
        "Fare": ("float", "票价"), 
        "SibSp": ("int", "堂兄弟/配偶数量"), 
        "Parch": ("int", "父母/子女数量")
    }, 
    func=predict_survival
)


