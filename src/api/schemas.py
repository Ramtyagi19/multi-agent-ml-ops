from pydantic import  BaseModel
from typing  import List, Optional

class Analyzerrequest(BaseModel):
    text:str
    tasks:List[str]

class Analyzerresponse(BaseModel):
    text:str
    tasks:List[str]



class AnalysisRequest(BaseModel):
    text: str
    tasks: List[str]    
       

class Analyzerresponse(BaseModel):
    classification: Optional[str] = None
    sentiment: Optional[str] = None
    summary: Optional[str] = None
    status: str      