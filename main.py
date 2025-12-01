import operator
from typing import Annotated, List, TypedDict, Union
import os
from dotenv import load_dotenv

# 假设你的 prompt 文件名为 prompts/prompt.py
from prompts.prompt import (
    member_gpt,
    member_claude,
    member_grok,
    leader_round_1,
    leader_round_n,
)

from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage
from langgraph.graph import StateGraph, END
# 加载 .env 文件中的环境变量
load_dotenv()

# ==========================================
# 0. 配置
# ==========================================
API_KEY = os.getenv("API_KEY") 
BASE_URL = os.getenv("BASE_URL") 

# 建议加上 timeout 防止卡死
llm_gpt = ChatOpenAI(model="gpt-4o", temperature=0.7, api_key=API_KEY, base_url=BASE_URL, request_timeout=60)
llm_claude = ChatOpenAI(model="claude-opus-4-5-20251101-thinking", temperature=0.6, api_key=API_KEY, base_url=BASE_URL, request_timeout=60)
llm_grok = ChatOpenAI(model="grok-4-1-fast-reasoning", temperature=0.8, api_key=API_KEY, base_url=BASE_URL, request_timeout=60)
llm_leader = ChatOpenAI(model="gemini-3-pro-preview", temperature=0.5, api_key=API_KEY, base_url=BASE_URL, request_timeout=60)

# ==========================================
# 1. 定义状态 (State)
# ==========================================
class DiscussionState(TypedDict):
    user_input: str
    round_count: int
    topic_background: str
    leader_instruction: str
    
    # 历史记录
    leader_history: str
    gpt_history: str
    claude_history: str
    grok_history: str
    
    # 本轮输出
    gpt_output: str
    claude_output: str
    grok_output: str

# ==========================================
# 2. 定义节点 (Nodes)
# ==========================================

def node_leader_init(state: DiscussionState):
    print("\n\n🚗 === [Phase 1: 组长初始化] ===")
    prompt = leader_round_1.format(user_input=state["user_input"])
    response = llm_leader.invoke([HumanMessage(content=prompt)]).content
    
    print(f"📋 议题设定: {response}")
    print("###"*10)
    return {
        "topic_background": response,
        "leader_instruction": response,
        # 必须在这里初始化所有历史为非 None 的字符串，否则后续字符串拼接会报错
        "leader_history": "【Round 0】: 启动项目。",
        "gpt_history": "暂无历史。",
        "claude_history": "暂无历史。",
        "grok_history": "暂无历史。",
        "round_count": 1
    }

def node_gpt(state: DiscussionState):
    print(f"\n🤖 --- [GPT (Round {state['round_count']})] ---")
    
    my_history = state.get("gpt_history", "暂无历史。")
    
    # 打印历史长度，检查是否真的有历史
    print(f"(GPT 读取历史长度: {len(my_history)} 字符)")

    prompt = member_gpt.format(
        leader_instruction=state["leader_instruction"],
        user_input=state["user_input"],
        history_analysis=my_history 
    )
    response = llm_gpt.invoke([HumanMessage(content=prompt)]).content
    
    # 累积历史
    new_history_entry = f"\n\n【Round {state['round_count']} 回答】:\n{response}"
    updated_history = my_history + new_history_entry
    
    print(f"GPT 输出: {response}")
    print("###"*10)
    
    return {
        "gpt_output": response,
        "gpt_history": updated_history
    }

def node_claude(state: DiscussionState):
    print(f"\n🧠 --- [Claude (Round {state['round_count']})] ---")
    
    my_history = state.get("claude_history", "暂无历史。")
    print(f"(Claude 读取历史长度: {len(my_history)} 字符)")
    
    prompt = member_claude.format(
        leader_instruction=state["leader_instruction"],
        user_input=state["user_input"],
        history_analysis=my_history
    )
    response = llm_claude.invoke([HumanMessage(content=prompt)]).content
    
    new_history_entry = f"\n\n【Round {state['round_count']} 回答】:\n{response}"
    updated_history = my_history + new_history_entry
    
    print(f"Claude 输出: {response}")
    print("###"*10)
    
    return {
        "claude_output": response,
        "claude_history": updated_history
    }

def node_grok(state: DiscussionState):
    print(f"\n🌶️ --- [Grok (Round {state['round_count']})] ---")
    
    my_history = state.get("grok_history", "暂无历史。")
    print(f"(Grok 读取历史长度: {len(my_history)} 字符)")
    
    prompt = member_grok.format(
        leader_instruction=state["leader_instruction"],
        user_input=state["user_input"],
        history_analysis=my_history
    )
    response = llm_grok.invoke([HumanMessage(content=prompt)]).content
    
    new_history_entry = f"\n\n【Round {state['round_count']} 回答】:\n{response}"
    updated_history = my_history + new_history_entry
    
    print(f"Grok 输出: {response}")
    print("###"*10)
    
    return {
        "grok_output": response,
        "grok_history": updated_history
    }

def node_leader_review(state: DiscussionState):
    print(f"\n\n⚖️ === [Phase 2: 组长评审 (Round {state['round_count']})] ===")
    
    # 确保读取到的都是字符串，防止报错
    gpt_out = state.get("gpt_output", "无")
    claude_out = state.get("claude_output", "无")
    grok_out = state.get("grok_output", "无")

    prompt = leader_round_n.format(
        user_input=state["user_input"],
        topic_background=state["topic_background"],
        leader_history_analysis=state["leader_history"], 
        member_gpt_analysis=gpt_out,
        member_claude_analysis=claude_out,
        member_grok_analysis=grok_out
    )
    
    print("组长正在思考决策...")
    response = llm_leader.invoke([HumanMessage(content=prompt)]).content
    
    # 这里是重点：打印必须显眼
    print(f"📢 组长决策结果:\n{response}")
    print("###"*10)
    
    new_leader_history = state["leader_history"] + f"\n\n【Round {state['round_count']} 决策】:\n{response}"
    
    return {
        "leader_instruction": response,
        "leader_history": new_leader_history,
        "round_count": state["round_count"] + 1
    }

# ==========================================
# 3. 构建图 (Graph)
# ==========================================

def build_graph():
    # 创建状态图（告诉langgraph要创造一个状态机，大家共用的内容结构是DiscussionState）
    workflow = StateGraph(DiscussionState)

    # 设置节点
    workflow.add_node("Leader_Init", node_leader_init)
    workflow.add_node("GPT", node_gpt)
    workflow.add_node("Claude", node_claude)
    workflow.add_node("Grok", node_grok)
    workflow.add_node("Leader_Review", node_leader_review)
    # 设置入口点
    workflow.set_entry_point("Leader_Init")
    # 连线
    workflow.add_edge("Leader_Init", "GPT")
    workflow.add_edge("GPT", "Claude")
    workflow.add_edge("Claude", "Grok")
    workflow.add_edge("Grok", "Leader_Review")

    def check_continuation(state: DiscussionState):
        instruction = state["leader_instruction"]
        # 如果指令包含 FINAL ANSWER 或 轮次 > 3 (防止跑太久)
        if "FINAL ANSWER" in instruction or state["round_count"] > 3:
            print("\n🛑 达到终止条件，讨论结束。")
            return END
        print("\n🔄 决策：继续下一轮讨论...")
        return "GPT"
    # 设置条件边，线运行check_continuation函数，根据返回值决定下一步去哪，默认走Leader_Review
    workflow.add_conditional_edges("Leader_Review", check_continuation)

    return workflow.compile()

# ==========================================
# 4. 运行
# ==========================================

if __name__ == "__main__":
    app = build_graph()
    
    # 【关键修复】初始化所有字段，避免 KeyError
    initial_state = {
        "user_input": "伦理会锁死ai的发展吗",
        "round_count": 0,
        "topic_background": "",
        "leader_instruction": "",
        "leader_history": "",
        "gpt_history": "",
        "claude_history": "",
        "grok_history": "",
        "gpt_output": "",
        "claude_output": "",
        "grok_output": ""
    }
    
    print("系统启动...")
    try:
        for event in app.stream(initial_state, {"recursion_limit": 20}):
            pass
    except Exception as e:
        print(f"❌ 发生错误: {e}")
    
    print("讨论结束。")
