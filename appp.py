import os
import json
import logging
from typing import Dict, List, Optional
import pandas as pd
from uuid import uuid4
from fastapi import FastAPI, Request, HTTPException, Form
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from dotenv import load_dotenv
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_openai.embeddings import OpenAIEmbeddings
from langchain_openai.chat_models import ChatOpenAI
from langchain.tools.retriever import create_retriever_tool
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage, ToolMessage
from langgraph.graph import StateGraph, MessagesState
from langgraph.prebuilt import tools_condition
from langchain.tools import Tool
from typing import Union, Dict, Any

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Load environment variables
load_dotenv()

# Configuration
OPENAI_API_KEY = os.getenv('OPENAI_API_KEY')
CSV_PATH = "newUniversities.csv"  
PERSIST_DIRECTORY = "Vector_db"
COLLECTION_NAME = "university_docs"

# Initialize FastAPI
app = FastAPI()
app.mount("/templates", StaticFiles(directory="templates"), name="templates")
templates = Jinja2Templates(directory="templates")

# Initialize LLM and embeddings
llm = ChatOpenAI(model="gpt-4o", temperature=0.5, api_key=OPENAI_API_KEY)
embedding_model = OpenAIEmbeddings(api_key=OPENAI_API_KEY)

def clean_tuition_fees(value):
    """Clean tuition fees values."""
    if pd.isna(value) or value == "":
        return ""
    cleaned = ''.join(c for c in str(value) if c.isdigit())
    cleaned = cleaned.rstrip('/')
    return cleaned if cleaned else ""

def load_and_process_data(csv_path):
    """Load and process CSV data."""
    df = pd.read_csv(csv_path)
    df.replace("-", "NotFound", inplace=True)
    df.replace("", "NotFound", inplace=True)
    df.drop(columns=["Unnamed: 0"], inplace=True)
    df.dropna(inplace=True)
    df['tuition_fees'] = df['tuition_fees'].apply(clean_tuition_fees)
    
    documents = []
    for _, row in df.iterrows():
        doc = f"""
        University Name: {row['university']}
        Type: {row['university_type']}
        City: {row['city']}
        Study Level: {row['study_level']}
        Major: {row['major_english']} ({row['major_arabic']} - {row['major_turkish']})
        Language: {row['language']}
        Tuition Fees: {row['tuition_fees']} {row['currency']}
        Notes: {row['notes']}
        University Info: {row['university_info']}
        Major Info: {row['major_info']}
        """
        documents.append(doc.strip())
    return documents

def initialize_vector_store(documents, embedding_model):
    """Initialize vector store and retriever."""
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=200,
        length_function=len,
        is_separator_regex=False,
    )
    
    chunks = text_splitter.create_documents(documents)
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embedding_model,
        persist_directory=PERSIST_DIRECTORY,
        collection_name="university_docs",
    )

    retriever = vectorstore.as_retriever(
        search_type="mmr",
        search_kwargs={
            "k": 20,
            "lambda_mult": 0.5,
            "score_threshold": 0.7,
            "fetch_k": 30
        }
    )
    return retriever

# Load data and initialize retriever
documents = load_and_process_data(CSV_PATH)
retriever = initialize_vector_store(documents, embedding_model)

# Create tool
tool_search = create_retriever_tool(
    retriever=retriever,
    name='search_university_information',
    description="Search information about universities including tuition fees, majors, etc."
)

tools = [tool_search]
llm_with_tools = llm.bind_tools(tools)

# System message
sys_msg = SystemMessage(content="""
You are Ema working for Emisa, a highly knowledgeable educational assistant. When answering queries:
1. **Comprehensive Analysis**: Carefully review ALL provided university information.
2. **Structured Response**: Present information clearly.
3. **Comparative Insights**: When appropriate.
4. **Complete Information**: Ensure all critical details are included.
5. **Language**: Respond in the user's language.
""")

# User session management
user_sessions: Dict[str, List] = {}

class State(MessagesState):
    summary: str

def reasoner(state: MessagesState):
    """Reasoner function for the graph."""
    messages = state['messages']
    response = llm_with_tools.invoke([sys_msg] + messages)

    if hasattr(response, 'tool_calls') and response.tool_calls:
        tool_calls = []
        for call in response.tool_calls:
            if isinstance(call, dict):
                if 'id' not in call:
                    call['id'] = str(uuid4())
                tool_calls.append(call)
            else:
                if not hasattr(call, 'id'):
                    call.id = str(uuid4())
                tool_calls.append(call)
        response.tool_calls = tool_calls

    return {"messages": [response]}

class FixedToolNode:
    """Fixed tool node for the graph."""
    def __init__(self, tools: List[Union[Tool, Dict[str, Any]]]):
        self.tools = {}
        for tool in tools:
            if isinstance(tool, Tool):
                self.tools[tool.name] = tool
            elif isinstance(tool, dict) and 'name' in tool:
                self.tools[tool['name']] = tool
            else:
                raise ValueError(f"Invalid tool format: {tool}")

    def __call__(self, state: dict) -> dict:
        messages = state["messages"]
        last_message = messages[-1]
        tool_calls = getattr(last_message, "tool_calls", [])
        tool_outputs = []

        for tool_call in tool_calls:
            if isinstance(tool_call, dict):
                tool_call_id = tool_call.get('id', str(uuid4()))
                tool_name = tool_call['name']
                tool_args = tool_call['args']
            else:
                tool_call_id = getattr(tool_call, 'id', str(uuid4()))
                tool_name = tool_call.name
                tool_args = tool_call.args

            try:
                tool = self.tools.get(tool_name)
                if tool is None:
                    raise ValueError(f"Tool {tool_name} not found")

                if isinstance(tool, Tool):
                    tool_output = tool.invoke(tool_args)
                else:
                    tool_output = tool['func'](**tool_args) if callable(tool['func']) else str(tool)

                tool_outputs.append(
                    ToolMessage(
                        content=str(tool_output),
                        tool_call_id=tool_call_id,
                        name=tool_name
                    )
                )
            except Exception as e:
                logger.error(f"Tool execution error: {str(e)}")
                tool_outputs.append(
                    ToolMessage(
                        content=f"Error: {str(e)}",
                        tool_call_id=tool_call_id,
                        name=tool_name
                    )
                )

        return {"messages": tool_outputs}

# Build the graph
builder = StateGraph(State)
builder.add_node("reasoner", reasoner)
builder.add_node("tools", FixedToolNode(tools))
builder.set_entry_point("reasoner")
builder.add_conditional_edges("reasoner", tools_condition)
builder.add_edge("tools", "reasoner")
react_graph = builder.compile()

# HTML Interface
@app.get("/", response_class=HTMLResponse)
async def get_chat_interface(request: Request):
    return templates.TemplateResponse("chat.html", {"request": request})

@app.post("/chat")
async def chat_endpoint(message: str = Form(...), session_id: str = Form(...)):
    """Handle chat messages."""
    try:
        if not message:
            raise HTTPException(status_code=400, detail="Message is required")

        # Initialize session if needed
        if session_id not in user_sessions:
            user_sessions[session_id] = [sys_msg]

        # Add user message
        user_sessions[session_id].append(HumanMessage(content=message))

        # Process message through the graph
        result = react_graph.invoke({"messages": user_sessions[session_id]})
        user_sessions[session_id] = result["messages"]

        # Get the last AI message
        ai_messages = [msg for msg in result["messages"] if isinstance(msg, AIMessage)]
        response_text = ai_messages[-1].content if ai_messages else "I couldn't process your request."

        return JSONResponse(content={"response": response_text, "session_id": session_id})

    except Exception as e:
        logger.error(f"Chat error: {str(e)}", exc_info=True)
        raise HTTPException(status_code=500, detail="Internal server error")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)