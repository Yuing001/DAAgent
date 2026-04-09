from agent import agent, load_csv

print("--- Titanic 数据科学助手已启动 (原生 Function Call 模式) ---")

# 启动时预加载数据
data_path = "F:/Aing_Work/titanic/Titanic_Agent/data/titanic_cleaned.csv"
print(f"正在预加载数据集: {data_path} ...")
print(f"系统: {load_csv(data_path)}\n")

while True:
    try:
        query = input("\n用户: ").strip()
        if not query: continue
        if query.lower() in ["exit", "退出", "quit"]: break
        
        # 直接使用 start()，Agently 会根据 register_tool 自动进行 Function Call 循环
        result = agent.input(query).start()
        print(f"\nAgent: {result}")
        
    except Exception as e:
        print(f"发生错误: {e}")
    except KeyboardInterrupt:
        break

print("\n对话结束！")
