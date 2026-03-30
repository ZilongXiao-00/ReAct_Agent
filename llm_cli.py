import os
import anthropic
from dotenv import load_dotenv
from typing import List, Dict

load_dotenv()

class LLM:
    def __init__(self, model: str = None, apiKey: str = None, baseUrl: str = None):
        # 从环境变量读取
        self.model = model or os.getenv("LLM_MODEL_ID")
        api_key = apiKey or os.getenv("LLM_API_KEY")
        base_url = baseUrl or os.getenv("LLM_BASE_URL")

        if not all([self.model, api_key, base_url]):
            raise ValueError("模型ID、API密钥和服务地址不能为空。")

        # 初始化 Anthropic 客户端
        # 注意：MiniMax 的 Anthropic 兼容层通常不需要特殊的 Header，
        # 但必须指定正确的 base_url。
        self.client = anthropic.Anthropic(
            api_key=api_key,
            base_url=base_url
        )

    def think(self, messages: List[Dict[str, str]], temperature: float = 0) -> str:
        print(f"🧠 正在通过 Anthropic 协议调用 {self.model} 模型...")
        
        # 提取 system prompt (Anthropic 的 API 中 system 是顶层参数)
        system_content = ""
        user_messages = []
        for msg in messages:
            if msg["role"] == "system":
                system_content = msg["content"]
            else:
                user_messages.append(msg)

        try:
            # 开启流式传输以便观察“思考过程”
            collected_text = []
            with self.client.messages.stream(
                model=self.model,
                max_tokens=4096,
                system=system_content,
                messages=user_messages,
                temperature=temperature,
            ) as stream:
                print("✅ 建立连接，输出内容：")
                for event in stream:
                    # 关键：MiniMax M2.5 的思考内容会通过 'thinking' 类型块返回
                    if event.type == "content_block_delta":
                        if event.delta.type == "thinking_delta":
                            # 打印思考过程（可以加个颜色区别）
                            print(f"\033[90m{event.delta.thinking}\033[0m", end="", flush=True)
                        elif event.delta.type == "text_delta":
                            # 打印最终回答
                            print(event.delta.text, end="", flush=True)
                            collected_text.append(event.delta.text)
            
            print() # 换行
            return "".join(collected_text)

        except Exception as e:
            print(f"❌ 调用失败: {e}")
            return None

# --- 使用示例 ---
if __name__ == '__main__':
    llmClient = LLM()
    exampleMessages = [
        {"role": "system", "content": "你是一个严谨的助手。"},
        {"role": "user", "content": "1.11 和 1.9 哪个大？"}
    ]
    llmClient.think(exampleMessages)