import re
from llm_cli import LLM
from ToolExecutor import ToolExecutor
from dotenv import load_dotenv
from search import search


REACT_PROMPT_TEMPLATE = """
请注意，你是一个有能力调用外部工具的智能助手。

可用工具如下:
{tools}

请严格按照以下格式进行回应:

Thought: 你的思考过程，用于分析问题、拆解任务和规划下一步行动。
Action: 你决定采取的行动，必须是以下格式之一:
- `{{tool_name}}[{{tool_input}}]`:调用一个可用工具。
- `Finish[最终答案]`:当你认为已经获得最终答案时。
- 当你收集到足够的信息，能够回答用户的最终问题时，你必须在Action:字段后使用 Finish[最终答案] 来输出最终答案。

**重要：每次只输出一个 Thought 和一个 Action，然后停止。不要自己生成 Observation，等待系统返回真实结果。**

现在，请开始解决以下问题:
Question: {question}
History: {history}
"""


class ReActAgent:
    def __init__(self, llm_client: LLM, tool_executor: ToolExecutor, max_steps: int = 5):
        self.llm_client = llm_client
        self.tool_executor = tool_executor
        self.max_steps = max_steps
        self.history = []

    def _parse_output(self, text: str):
        """解析LLM的输出，提取Thought和Action。
        """
        # Thought: 匹配到 Action: 或文本末尾
        thought_match = re.search(r"Thought:\s*(.*?)(?=\nAction:|$)", text, re.DOTALL)
        # Action: 匹配到文本末尾
        # action_match = re.search(r"Action:\s*(.*?)$", text, re.DOTALL)
        action_match = re.search(r"Action:\s*(.*?)(?:\n|$)", text)
        thought = thought_match.group(1).strip() if thought_match else None
        action = action_match.group(1).strip() if action_match else None
        return thought, action

    def _parse_action(self, action_text: str):
        """解析Action字符串，提取工具名称和输入。
        """
        match = re.match(r"(\w+)\[(.*)\]", action_text, re.DOTALL)
        if match:
            return match.group(1), match.group(2)
        return None, None

    def run(self, question: str):
        """
        运行ReAct智能体来回答一个问题。
        """
        self.history = [] # 每次运行时重置历史记录
        current_step = 0

        while current_step < self.max_steps:
            current_step += 1
            print(f"--- 第 {current_step} 步 ---")

            # 1. 格式化提示词
            tools_desc = self.tool_executor.getAvailableTools()
            history_str = "\n".join(self.history)
            prompt = REACT_PROMPT_TEMPLATE.format(
                tools=tools_desc,
                question=question,
                history=history_str
            )

            # 2. 调用LLM进行思考
            messages = [{"role": "user", "content": prompt}]
            response_text = self.llm_client.think(messages=messages)
            
            if not response_text:
                print("错误:LLM未能返回有效响应。")
                break
            # 3. 解析LLM的输出
            thought, action = self._parse_output(response_text)
            
            #为了简化agent的输出内容，如果需要调试，可以取消注释
            # if thought:
            #     print(f"思考: {thought}")

            if not action:
                print("警告:未能解析出有效的Action，流程终止。")
                break

            # 4. 执行Action
            if action.startswith("Finish"):
                # 如果是Finish指令，提取最终答案并结束
                final_answer = re.match(r"Finish\[(.*)\]", action).group(1)
                print(f"🎉 最终答案: {final_answer}")
                return final_answer
            
            tool_name, tool_input = self._parse_action(action)
            if not tool_name or not tool_input:
                # ... 处理无效Action格式 ...
                continue

            print(f"🎬 行动: {tool_name}[{tool_input}]")
            
            tool_function = self.tool_executor.getTool(tool_name)
            if not tool_function:
                observation = f"错误:未找到名为 '{tool_name}' 的工具。"
            else:
                observation = tool_function(tool_input) # 调用真实工具
                print(f"👀 观察: {observation}")
            
            # 将本轮的Action和Observation添加到历史记录中
            self.history.append(f"Action: {action}")
            self.history.append(f"Observation: {observation}")

        # 循环结束
        print("已达到最大步数，流程终止。")
        return None

    
if __name__ == '__main__':
    # 1. 加载环境变量 (获取 LLM 和 SerpApi 的 Key)
    load_dotenv()
    
    # 2. 初始化工具执行器并注册工具
    executor = ToolExecutor()
    # 这里的描述很重要，会直接放入 Prompt 引导 LLM 选择
    search_desc = "一个网页搜索引擎。当你需要回答关于时事、事实以及在你的知识库中找不到的信息时，应使用此工具。"
    executor.registerTool("Search", search_desc, search)
    
    # 3. 初始化 LLM 客户端
    # 确保你的 LLM 构造函数能正确读取环境变量中的 API_KEY
    llm_client = LLM()
    
    # 4. 创建 ReAct 智能体实例
    # max_steps 设为 5 防止死循环，如果任务复杂可以调大
    agent = ReActAgent(llm_client=llm_client, tool_executor=executor, max_steps=5)
    
    # 5. 测试一个需要实时搜索的问题
    user_question = "英伟达最新的GPU型号是什么？并简要说明其发布背景。"
    
    print(f"🚀 智能体启动，目标问题: {user_question}\n")
    
    result = agent.run(user_question)
    
    if result:
        print("\n======================================")
        print(f"✅ 任务完成！智能体最终回复：\n{result}")
        print("======================================")
    else:
        print("\n❌ 智能体未能得出最终结论。")