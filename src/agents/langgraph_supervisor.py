from langgraph.graph import StateGraph, END

from .state import AgentState


def build_graph(classifier, sentiment, summarizer):
    workflow = StateGraph(AgentState)

    workflow.add_node(
        "classifier",
        classifier
    )

    workflow.add_node(
        "sentiment",
        sentiment
    )

    workflow.add_node(
        "summarizer",
        summarizer
    )

    workflow.set_entry_point(
        "classifier"
    )

    workflow.add_edge(
        "classifier",
        "sentiment"
    )

    workflow.add_edge(
        "sentiment",
        "summarizer"
    )

    workflow.add_edge(
        "summarizer",
        END
    )

    return workflow.compile()