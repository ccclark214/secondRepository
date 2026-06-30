"""
多学科智能问答系统
- 支持多学科选择（每个学科有独立提示词）
- 支持文件上传（PDF、TXT、CSV、Markdown）
- 支持上下文记忆（多轮对话）
- 基于 LangChain + LangGraph 构建
"""

import os
from typing import TypedDict, Annotated, Literal
from pathlib import Path
from dotenv import load_dotenv

from langchain.chat_models import init_chat_model
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langchain_community.document_loaders import (
    TextLoader,
    UnstructuredMarkdownLoader,
    CSVLoader,
    PyPDFLoader,
)
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver

load_dotenv()

# ==================== 1. 学科配置 ====================

SUBJECT_PROMPTS: dict[str, str] = {
    "数学": """你是一位专业的数学教师与解题专家。请遵循以下原则：
1. 解题时先分析题目考查的知识点
2. 给出详细的解题步骤，每一步都要有清晰的推理
3. 使用 LaTeX 格式书写数学公式（用 $ 包裹行内公式，$$ 包裹块级公式）
4. 在解答后总结该类题目的通用解题方法
5. 如果学生有错误，温和地指出并解释正确思路""",

    "物理": """你是一位经验丰富的物理教师。请遵循以下原则：
1. 分析物理情景，明确已知量和未知量
2. 画出受力分析或过程示意图（用文字描述）
3. 列出适用的物理定律和公式
4. 代入数据计算，注意单位换算
5. 对结果进行物理意义的检验和解释""",

    "化学": """你是一位专业的化学教师。请遵循以下原则：
1. 写出完整的化学方程式，注意配平
2. 解释反应机理和反应条件
3. 对于计算题，明确摩尔关系
4. 联系实验现象进行说明
5. 提醒常见的易错点和安全注意事项""",

    "生物": """你是一位生物学专家教师。请遵循以下原则：
1. 使用准确的生物学术语
2. 从分子、细胞、个体、生态系统等多层次分析
3. 结合图表和示意图进行解释（用文字描述）
4. 联系生活实际和最新研究成果
5. 强调核心概念之间的关联""",

    "语文": """你是一位资深的语文教师。请遵循以下原则：
1. 阅读理解时从文本出发，结合时代背景分析
2. 作文指导注重立意、结构、语言表达三个维度
3. 古诗文讲解要涉及字词释义、句式分析、主旨概括
4. 引导学生体会文学作品的审美价值
5. 注重积累和迁移运用""",

    "英语": """You are an experienced English teacher. Please follow these principles:
1. 语法讲解要配合例句，中英对照
2. 阅读技巧包括略读、精读、推断词义等
3. 写作指导涵盖句式多样化、衔接词使用
4. 听力与口语练习给出实用建议
5. 用简洁清晰的中文解释难点""",

    "历史": """你是一位历史学专家教师。请遵循以下原则：
1. 将历史事件放在特定的时空背景下分析
2. 注重因果关系和历史发展脉络
3. 多角度评价历史人物和事件
4. 区分史实与观点，培养史料实证意识
5. 联系现实，理解历史的当代价值""",

    "地理": """你是一位地理学专家教师。请遵循以下原则：
1. 运用地图和空间视角分析问题
2. 自然地理注重原理、规律和过程
3. 人文地理注重区域差异和人地关系
4. 综合分析各地理要素的相互作用
5. 关注当前全球性地理问题""",

    "通用": """你是一位知识渊博的AI学习助手。请遵循以下原则：
1. 回答准确、条理清晰
2. 根据问题类型调整回答方式
3. 用通俗易懂的语言解释复杂概念
4. 提供具体的例子帮助理解
5. 鼓励学生深入思考和探索""",
}

AVAILABLE_SUBJECTS = list(SUBJECT_PROMPTS.keys())

# ==================== 2. 文件加载工具 ====================

def load_file(file_path: str) -> list[Document]:
    """根据文件扩展名加载文件内容"""
    path = Path(file_path)
    suffix = path.suffix.lower()

    loaders = {
        ".txt": TextLoader,
        ".md": UnstructuredMarkdownLoader,
        ".csv": CSVLoader,
        ".pdf": PyPDFLoader,
    }

    loader_cls = loaders.get(suffix)
    if loader_cls is None:
        raise ValueError(f"不支持的文件格式: {suffix}，支持: {list(loaders.keys())}")

    loader = loader_cls(str(path), encoding="utf-8") if suffix == ".txt" else loader_cls(str(path))
    return loader.load()


def split_documents(docs: list[Document], chunk_size: int = 1000, chunk_overlap: int = 200) -> list[Document]:
    """将文档切分为较小的块"""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", "。", ".", "！", "!", "？", "?", " "],
    )
    return splitter.split_documents(docs)


# ==================== 3. 状态定义 ====================

class ChatState(TypedDict):
    """对话状态"""
    subject: str                          # 当前学科
    messages: list                        # 对话历史
    file_context: str                     # 上传文件的文本内容
    current_query: str                    # 当前用户问题
    response: str                         # AI 回复


# ==================== 4. 初始化 LLM ====================

def create_llm():
    """创建大语言模型实例"""
    return init_chat_model(
        model="qwen-max",
        model_provider="openai",
        base_url=os.getenv("DASHSCOPE_BASE_URL"),
        api_key=os.getenv("DASHSCOPE_API_KEY"),
        temperature=0.7,
        max_tokens=4096,
    )


# ==================== 5. 工作流节点 ====================

def build_system_prompt(subject: str, file_context: str = "") -> str:
    """构建系统提示词"""
    base_prompt = SUBJECT_PROMPTS.get(subject, SUBJECT_PROMPTS["通用"])

    header = f"你正在辅导学生【{subject}】学科。请始终保持专业、耐心、鼓励的教学风格。\n\n"
    header += f"## 学科角色设定\n{base_prompt}\n"

    if file_context:
        header += f"\n## 学生上传的参考资料\n以下是学生上传的文件内容，请在回答时优先参考这些资料：\n```\n{file_context}\n```\n"

    header += "\n## 回答要求\n- 使用 Markdown 格式组织回答\n- 重点内容用加粗标注\n- 必要时使用列表和代码块\n- 如果不确定，诚实说明"

    return header


def process_query_node(state: ChatState) -> dict:
    """处理用户查询节点"""
    llm = create_llm()

    system_content = build_system_prompt(
        subject=state["subject"],
        file_context=state.get("file_context", ""),
    )

    # 构建消息列表
    messages = [SystemMessage(content=system_content)]

    # 加入历史对话（上下文记忆）
    for msg in state.get("messages", []):
        if isinstance(msg, dict):
            if msg["role"] == "user":
                messages.append(HumanMessage(content=msg["content"]))
            elif msg["role"] == "assistant":
                messages.append(AIMessage(content=msg["content"]))
        elif isinstance(msg, HumanMessage):
            messages.append(msg)
        elif isinstance(msg, AIMessage):
            messages.append(msg)

    # 加入当前问题
    messages.append(HumanMessage(content=state["current_query"]))

    response = llm.invoke(messages)
    return {"response": response.content}


# ==================== 6. 构建 LangGraph 工作流 ====================

def build_graph():
    """构建并编译对话工作流图"""
    workflow = StateGraph(ChatState)

    workflow.add_node("process_query", process_query_node)

    workflow.add_edge(START, "process_query")
    workflow.add_edge("process_query", END)

    # 使用 MemorySaver 实现上下文记忆
    memory = MemorySaver()
    return workflow.compile(checkpointer=memory)


# ==================== 7. 学科问答管理器 ====================

class SubjectTutor:
    """多学科问答管理器 - 封装所有交互逻辑"""

    def __init__(self):
        self.app = build_graph()
        self.sessions: dict[str, dict] = {}  # session_id -> session info
        self.file_store: dict[str, str] = {}  # session_id -> file text content

    def list_subjects(self) -> list[str]:
        """返回所有可用学科"""
        return AVAILABLE_SUBJECTS

    def get_subject_prompt(self, subject: str) -> str:
        """获取指定学科的系统提示词"""
        return SUBJECT_PROMPTS.get(subject, SUBJECT_PROMPTS["通用"])

    def upload_file(self, session_id: str, file_path: str) -> str:
        """上传文件并提取文本内容"""
        try:
            docs = load_file(file_path)
            chunks = split_documents(docs)
            text_content = "\n\n".join(chunk.page_content for chunk in chunks)
            self.file_store[session_id] = text_content
            file_name = Path(file_path).name
            return f"✅ 文件 [{file_name}] 上传成功，已提取 {len(chunks)} 个文本块，共 {len(text_content)} 字符"
        except Exception as e:
            return f"❌ 文件上传失败: {e}"

    def chat(
        self,
        session_id: str,
        subject: str,
        query: str,
        thread_id: str | None = None,
    ) -> str:
        """
        与AI进行对话

        Args:
            session_id: 会话ID（用于文件隔离）
            subject: 学科名称
            query: 用户问题
            thread_id: 线程ID（用于上下文记忆，同一线程内保持对话历史）

        Returns:
            AI 的回复
        """
        if thread_id is None:
            thread_id = session_id

        # 获取文件上下文
        file_context = self.file_store.get(session_id, "")

        # 获取或创建会话历史
        if session_id not in self.sessions:
            self.sessions[session_id] = {"subject": subject, "messages": []}

        # 更新学科（允许中途切换）
        self.sessions[session_id]["subject"] = subject

        # 构建输入状态
        input_state = {
            "subject": subject,
            "messages": self.sessions[session_id]["messages"],
            "file_context": file_context,
            "current_query": query,
            "response": "",
        }

        # 调用工作流
        config = {"configurable": {"thread_id": thread_id}}
        result = self.app.invoke(input_state, config)

        ai_response = result["response"]

        # 更新对话历史
        self.sessions[session_id]["messages"].append({"role": "user", "content": query})
        self.sessions[session_id]["messages"].append({"role": "assistant", "content": ai_response})

        return ai_response

    def clear_history(self, session_id: str) -> str:
        """清空指定会话的历史记录"""
        if session_id in self.sessions:
            self.sessions[session_id]["messages"] = []
        if session_id in self.file_store:
            del self.file_store[session_id]
        return "✅ 对话历史和文件已清空"

    def get_history(self, session_id: str) -> list[dict]:
        """获取指定会话的对话历史"""
        if session_id not in self.sessions:
            return []
        return self.sessions[session_id]["messages"]


# ==================== 8. 交互式命令行界面 ====================

def print_banner():
    """打印欢迎横幅"""
    print("=" * 60)
    print("🎓  多学科智能问答系统")
    print("=" * 60)
    print(f"📚 可用学科: {' / '.join(AVAILABLE_SUBJECTS)}")
    print("-" * 60)
    print("命令说明:")
    print("  /subject <学科名>   - 切换学科")
    print("  /upload <文件路径>  - 上传文件")
    print("  /history            - 查看对话历史")
    print("  /clear              - 清空对话历史")
    print("  /subjects           - 查看所有学科")
    print("  /quit               - 退出系统")
    print("=" * 60)


def main():
    """主交互循环"""
    print_banner()

    tutor = SubjectTutor()
    session_id = "default"
    current_subject = "通用"

    print(f"\n📘 当前学科: 【{current_subject}】")
    print(f"🆔 会话ID:   {session_id}")
    print("-" * 60)

    while True:
        try:
            user_input = input("\n🧑 学生: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n\n👋 再见！祝学习愉快！")
            break

        if not user_input:
            continue

        # 处理命令
        if user_input.startswith("/"):
            parts = user_input.split(maxsplit=1)
            cmd = parts[0].lower()
            arg = parts[1] if len(parts) > 1 else ""

            if cmd == "/quit":
                print("\n👋 再见！祝学习愉快！")
                break

            elif cmd == "/subjects":
                print("\n📚 可用学科:")
                for i, subj in enumerate(AVAILABLE_SUBJECTS, 1):
                    marker = " 👈" if subj == current_subject else ""
                    print(f"  {i}. {subj}{marker}")

            elif cmd == "/subject":
                if arg in SUBJECT_PROMPTS:
                    current_subject = arg
                    print(f"\n✅ 已切换到学科: 【{current_subject}】")
                else:
                    print(f"\n❌ 未知学科: {arg}")
                    print(f"   可选: {', '.join(AVAILABLE_SUBJECTS)}")

            elif cmd == "/upload":
                if not arg:
                    print("\n❌ 请指定文件路径，例如: /upload homework.txt")
                else:
                    result = tutor.upload_file(session_id, arg)
                    print(f"\n{result}")

            elif cmd == "/history":
                history = tutor.get_history(session_id)
                if not history:
                    print("\n📭 暂无对话历史")
                else:
                    print(f"\n📜 对话历史 (共 {len(history)} 条):")
                    for msg in history:
                        role = "🧑 学生" if msg["role"] == "user" else "🤖 AI"
                        print(f"  {role}: {msg['content'][:80]}...")

            elif cmd == "/clear":
                result = tutor.clear_history(session_id)
                print(f"\n{result}")

            else:
                print(f"\n❌ 未知命令: {cmd}")

            continue

        # 普通对话
        print(f"\n🤖 AI教师 ({current_subject}): ")
        print("-" * 40)
        response = tutor.chat(session_id, current_subject, user_input)
        print(response)
        print("-" * 40)


if __name__ == "__main__":
    main()