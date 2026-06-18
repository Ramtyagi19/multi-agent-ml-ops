from typing import TypedDict, List, Optional, Annotated
from typing import Any

# Custom function to merge dictionaries
def merge_dicts(a: dict, b: dict) -> dict:
    return {**a, **b}

class AgentState(TypedDict):
    input_text: str
    requested_tasks: List[str]
    # Replace operator.add with your merge function
    classification: Annotated[dict, merge_dicts] 
    sentiment: Annotated[dict, merge_dicts]
    summary: Annotated[str, None] # Summary is a string, no reducer needed (or use your own logic)
    status: str