from langgraph.graph import StateGraph, START, END
from langgraph.types import Send
from src.agents.state import AgentState

class SupervisorGraph:
    def __init__(self, classifier_agent, sentiment_agent, summarizer_agent):
        self.classifier_agent = classifier_agent
        self.sentiment_agent = sentiment_agent
        self.summarizer_agent = summarizer_agent
        self.graph = self.build()

    async def supervisor_node(self, state: AgentState):
        return state

    def route_tasks(self, state: AgentState):
        sends = []
        tasks = state.get("requested_tasks", [])
        
        # Ensure these strings match the request JSON exactly
        for task in tasks:
            if task == "classification": # Changed from "classifier"
                sends.append(Send("classifier", state))
            elif task == "sentiment": 
                sends.append(Send("sentiment", state))
            elif task == "summarization": # Changed from "summarizer"
                sends.append(Send("summarizer", state))
        return sends

    async def aggregator(self, state: AgentState):
        return {
            "status": "completed",
            "classification": state.get("classification"),
            "sentiment": state.get("sentiment"),
            "summary": state.get("summary")
        }

    def build(self):
        graph = StateGraph(AgentState)
        graph.add_node("supervisor", self.supervisor_node)
        graph.add_node("classifier", self.classifier_agent)
        graph.add_node("sentiment", self.sentiment_agent)
        graph.add_node("summarizer", self.summarizer_agent)
        graph.add_node("aggregator", self.aggregator)

        graph.add_edge(START, "supervisor")
        graph.add_conditional_edges("supervisor", self.route_tasks)
        graph.add_edge("classifier", "aggregator")
        graph.add_edge("sentiment", "aggregator")
        graph.add_edge("summarizer", "aggregator")
        graph.add_edge("aggregator", END)
        return graph.compile()