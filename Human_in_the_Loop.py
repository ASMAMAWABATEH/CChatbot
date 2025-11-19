# full_agent_with_hitl.py
# Single-file agent: LangGraph + persistent session memory + HITL reviewer API
# Requirements: python-dotenv, google-genai, langgraph, langchain, fastapi, pydantic, uvicorn
# (Install as needed in your environment)

from typing import TypedDict, List, Optional, Dict, Any
from langgraph.graph import StateGraph, END
from langchain.tools import tool
from google import genai
import os
from dotenv import load_dotenv
import uuid
import time
from fastapi import FastAPI, HTTPException
from fastapi import FastAPI

app = FastAPI(title="HITL Reviewer API")

from pydantic import BaseModel

# -----------------------
# 0) Config + Gemini client (single, correct import)
# -----------------------
load_dotenv()
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
if not GOOGLE_API_KEY:
    raise RuntimeError("Set GOOGLE_API_KEY in your environment (e.g. .env) before running.")

client = genai.Client(api_key=GOOGLE_API_KEY)

# -----------------------
# 1) AgentState definition
# -----------------------
class AgentState(TypedDict):
    user_question: str
    faq_answer: str
    answer: str
    route: str
    messages: List[dict]
    history: List[str]
    meta: Dict[str, Any]

# -----------------------
# 2) FAQ helper
# -----------------------
def get_faq_answer(question: str) -> str:
    faq_db = {
        "leave policy": "Our company gives 20 paid leaves per year.",
        "sick leave": "Employees may take up to 10 sick days per year.",
        "working hours": "Working hours: 9 AM — 6 PM (Mon–Fri).",
        "holiday policy": "We have 10 public holidays per year.",
        "remote work": "Employees can work remotely 2 days per week."
    }
    ql = question.lower()
    for key, val in faq_db.items():
        if key in ql:
            return val
    # fallback small-FAQ fuzzy match: if keyword 'leave' present, return leave policy
    if "leave" in ql:
        return faq_db.get("leave policy")
    return "No FAQ found."

# -----------------------
# 3) Memory node (persistent chat memory)
# -----------------------
def memory_node(state: AgentState) -> AgentState:
    user_msg = state.get("user_question", "")
    # append user message to messages and history
    state.setdefault("messages", []).append({"role": "user", "content": user_msg})
    state.setdefault("history", []).append(user_msg)
    return state

# -----------------------
# 4) Router node
# -----------------------
def chatbot(state: AgentState) -> AgentState:
    q = state.get("user_question", "").lower()
    if any(k in q for k in ["leave", "holiday", "remote", "working hours", "sick"]):
        state["route"] = "HR"
    elif any(k in q for k in ["finance", "revenue", "sales", "profit", "quarter"]):
        state["route"] = "FINANCE"
    elif any(k in q for k in ["policy", "faq", "rules"]):
        state["route"] = "FAQ"
    else:
        state["route"] = "Core_LLM"
    return state

# -----------------------
# 5) HR node (uses memory)
# -----------------------
def hr_node(state: AgentState) -> AgentState:
    question = state.get("user_question", "")
    past_context = "\n".join(state.get("history", [])[-3:])
    hr_answer = (
        f"[HR Assistant]\n"
        f"Recent questions:\n{past_context}\n\n"
        f"Answer:\n{get_faq_answer(question)}"
    )
    state["answer"] = hr_answer
    state.setdefault("messages", []).append({"role": "assistant", "content": hr_answer})
    return state

# -----------------------
# 6) Finance node (uses memory)
# -----------------------
def finance_node(state: AgentState) -> AgentState:
    question = state.get("user_question", "")
    past = "\n".join(state.get("history", [])[-5:])
    fin_answer = (
        f"[Finance Assistant]\n"
        f"Context:\n{past}\n\n"
        f"Interpreting your question:\n'{question}'\n"
        "Financial records access not enabled yet."
    )
    state["answer"] = fin_answer
    state.setdefault("messages", []).append({"role": "assistant", "content": fin_answer})
    return state

# -----------------------
# 7) FAQ node
# -----------------------
def faq_node(state: AgentState) -> AgentState:
    question = state.get("user_question", "")
    faq_ans = get_faq_answer(question)
    state["faq_answer"] = faq_ans
    state["answer"] = faq_ans
    state.setdefault("messages", []).append({"role": "assistant", "content": faq_ans})
    return state

# -----------------------
# 8) LLM tool (Gemini) - exposed as a tool that returns text
# -----------------------
@tool
def llm_tool(query: str) -> str:
    """Call Google Gemini to answer general queries. Keep prompt short."""
    # Using models.generate_content as in your working setup
    response = client.models.generate_content(
        model="gemini-2.0-flash",
        contents=query
    )
    # response may have .text or nested structure depending on genai version; using .text is what you used
    return getattr(response, "text", str(response))

# -----------------------
# 9) General LLM node (uses last messages as context)
# -----------------------
def general_llm_node(state: AgentState) -> AgentState:
    question = state.get("user_question", "")
    last_msgs = "\n".join(m["content"] for m in state.get("messages", [])[-6:])
    prompt = f"Conversation so far:\n{last_msgs}\n\nUser: {question}\nAssistant:"
    # call the llm tool
    # Depending on tool wrapper, llm_tool.run(...) may be available
    try:
        answer = llm_tool.run(prompt)
    except Exception:
        # fallback: call client directly (safe fallback)
        resp = client.models.generate_content(model="gemini-2.0-flash", contents=prompt)
        answer = getattr(resp, "text", str(resp))
    state["answer"] = answer
    state.setdefault("messages", []).append({"role": "assistant", "content": answer})
    return state

# -----------------------
# 10) HITL: review queue and scorer
# -----------------------
REVIEW_QUEUE: List[Dict[str, Any]] = []  # in-memory; swap for DB in prod

def simple_confidence_scorer(answer: str, question: str) -> float:
    lower = (answer or "").lower()
    uncertain_phrases = [
        "no faq found", "not enabled", "i don't know", "not sure",
        "cannot", "couldn't", "unable", "no answer", "no data"
    ]
    length_score = max(0.25, 1.0 - (len(answer or "") / 1200))  # keep baseline
    penalty = 0.0
    for p in uncertain_phrases:
        if p in lower:
            penalty += 0.45
    sensitive_keywords = ["terminate", "fire", "salary", "discipline", "lawsuit", "legal", "fired"]
    if any(k in (question or "").lower() for k in sensitive_keywords):
        penalty += 0.2
    score = max(0.0, min(1.0, length_score - penalty))
    return score

def hitl_node(state: AgentState, threshold: float = 0.55) -> AgentState:
    proposed = state.get("answer", "") or ""
    question = state.get("user_question", "") or ""
    score = simple_confidence_scorer(proposed, question)
    state.setdefault("meta", {})
    state["meta"]["confidence"] = score
    if score < threshold:
        review_id = str(uuid.uuid4())
        review_item = {
            "id": review_id,
            "created_at": time.time(),
            "session_state": state.copy(),
            "suggested_reply": proposed,
            "status": "PENDING",
            "human_reply": None,
            "notes": None
        }
        REVIEW_QUEUE.append(review_item)
        pending_msg = (
            "Thanks — your request needs a quick human review. We'll get back to you shortly."
        )
        state["answer"] = pending_msg
        state["meta"]["pending_review_id"] = review_id
    return state

def apply_human_decision(review_id: str, human_reply: Optional[str], approval: bool, notes: Optional[str] = None):
    for item in REVIEW_QUEUE:
        if item["id"] == review_id:
            if item["status"] != "PENDING":
                raise ValueError("Review item already processed.")
            item["human_reply"] = human_reply
            item["notes"] = notes
            item["status"] = "APPROVED" if approval else "REJECTED"
            if approval and human_reply is not None:
                # update snapshot state so the session can pick it up
                item["session_state"]["answer"] = human_reply
                item["session_state"].setdefault("messages", []).append({"role": "assistant", "content": human_reply})
            else:
                item["session_state"]["answer"] = "[HUMAN REJECTED SUGGESTED REPLY]"
            return item
    raise KeyError("Review id not found")

# -----------------------
# 11) Build the graph and insert HITL node
# -----------------------
graph = StateGraph(AgentState)

graph.add_node("Memory", memory_node)
graph.add_node("Chatbot", chatbot)
graph.add_node("FAQ", faq_node)
graph.add_node("HR", hr_node)
graph.add_node("FINANCE", finance_node)
graph.add_node("Core_LLM", general_llm_node)
graph.add_node("HITL", hitl_node)

graph.set_entry_point("Memory")
graph.add_edge("Memory", "Chatbot")

graph.add_conditional_edges(
    "Chatbot",
    lambda s: s["route"],
    {
        "FAQ": "FAQ",
        "HR": "HR",
        "FINANCE": "FINANCE",
        "Core_LLM": "Core_LLM",
    }
)

# send each agent result to HITL, then to END
graph.add_edge("FAQ", "HITL")
graph.add_edge("HR", "HITL")
graph.add_edge("FINANCE", "HITL")
graph.add_edge("Core_LLM", "HITL")

graph.add_edge("HITL", END)

graph = graph.compile()

# -----------------------
# 12) Persistent session wrapper with apply_review_snapshot
# -----------------------
class AgentSession:
    def __init__(self, graph):
        self.graph = graph
        self.state: AgentState = {
            "user_question": "",
            "messages": [],
            "history": [],
            "faq_answer": "",
            "answer": "",
            "route": "",
            "meta": {}
        }

    def send(self, user_msg: str) -> str:
        """Send a message to the agent and keep state persistent across turns."""
        self.state["user_question"] = user_msg
        # invoke graph using existing persistent state
        self.state = self.graph.invoke(self.state)
        return self.state.get("answer", "")

    def apply_review_snapshot(self, review_item: dict):
        """Apply a review snapshot (after human approval) to this session so conversation continues."""
        snap = review_item.get("session_state")
        if not snap:
            raise ValueError("Review item does not contain session_state")
        # shallow copy to avoid shared references surprises
        self.state = dict(snap)
        return self.state

# create the persistent session object
session = AgentSession(graph)

# -----------------------
# 13) FastAPI HITL reviewer API
# -----------------------
app = FastAPI(title="HITL Reviewer API")

class ReviewDecision(BaseModel):
    approval: bool
    human_reply: Optional[str] = None
    notes: Optional[str] = None

@app.get("/reviews/pending")
def list_pending():
    return [
        {
            "id": r["id"],
            "created_at": r["created_at"],
            "suggested_reply": r["suggested_reply"],
            "status": r["status"]
        }
        for r in REVIEW_QUEUE if r["status"] == "PENDING"
    ]

@app.get("/reviews/{review_id}")
def get_review(review_id: str):
    for r in REVIEW_QUEUE:
        if r["id"] == review_id:
            return r
    raise HTTPException(status_code=404, detail="Review id not found")

@app.post("/reviews/{review_id}/decision")
def post_decision(review_id: str, decision: ReviewDecision):
    try:
        item = apply_human_decision(review_id, decision.human_reply, decision.approval, decision.notes)
        return {"ok": True, "item": item}
    except KeyError:
        raise HTTPException(status_code=404, detail="Review id not found")
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

# -----------------------
# 14) Example interactive usage (not run automatically)
# -----------------------
if __name__ == "__main__":
    # Quick example of using the session in a REPL / notebook:
    print("Example conversation using persistent session (local run).")
    print("You can start the reviewer API with: uvicorn full_agent_with_hitl:app --reload")
    print("-" * 60)

    # Example conversation (single-run demo)
    print("User -> What is the policy regarding sick leave?")
    reply = session.send("What is the policy regarding sick leave?")
    print("Agent:", reply)
    print("Current session meta:", session.state.get("meta"))

    # If message was flagged, show pending reviews and manual apply
    pending = [r for r in REVIEW_QUEUE if r["status"] == "PENDING"]
    if pending:
        rid = pending[0]["id"]
        print("A pending review was created:", rid)
        print("Suggested reply for review:", pending[0]["suggested_reply"])
        # Manually (demo) approve with a small edit:
        apply_human_decision(rid, human_reply="Our company gives 20 paid leaves per year.", approval=True, notes="approved")
        updated = [r for r in REVIEW_QUEUE if r["id"] == rid][0]
        # apply snapshot into session
        session.apply_review_snapshot(updated)
        print("After approval, agent last message:", session.state["messages"][-1])
    else:
        print("No pending review for that turn.")

    # OPTIONAL: start the FastAPI app directly (uncomment to run HTTP server)
    # import uvicorn
    # uvicorn.run("full_agent_with_hitl:app", host="127.0.0.1", port=8000, reload=True)
