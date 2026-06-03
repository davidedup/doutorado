from dotenv import load_dotenv
from langgraph.graph import StateGraph, START, END
from langgraph.graph import MessagesState
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.checkpoint.memory import InMemorySaver
from prompts import build_anamnese_agent_prompt, build_supervisor_agent_prompt, build_diagnosis_agent_prompt, build_conversation_agent_prompt, build_exam_agent_prompt, build_diagnosis_evaluator_agent_prompt
from langchain_community.vectorstores import Chroma
from langchain_openai import OpenAIEmbeddings
from typing import Annotated

load_dotenv()

# --------------------
# LLM
# --------------------
llm = ChatOpenAI(
    model="gpt-4o-mini"
)

persist_directory = './dados_paciente/'
embedding = OpenAIEmbeddings()
vectordb = Chroma(persist_directory=persist_directory, 
                  embedding_function=embedding)
retriever = vectordb.as_retriever()

# --------------------
# Graph
# --------------------
class GraphState(MessagesState):
    patient_general_data: str
    diagnosis: str

def supervisor_node(state: GraphState) -> GraphState:
    print("Entrou no nó supervisor")
    print(state["messages"][-1].content)
    
    prompt = build_supervisor_agent_prompt(state["messages"][-1].content)

    messages = [
        SystemMessage(content=prompt),
        *state["messages"]
    ]

    response = llm.invoke(messages)
    print(response.content)

    return {
        "messages": [response]
    }

def get_next_node(state: GraphState) -> str:
    print("Analisando para qual nó ir a seguir...")
    ultima_mensagem = state["messages"][-1].content.lower()
    print(ultima_mensagem)
    if "exam" in ultima_mensagem:
        print("Rumo ao nó EXAME")
        return "EXAM"
    elif "anamnese" in ultima_mensagem:
        print("Rumo ao nó ANAMENESE")
        return "ANAMNESE"
    elif "conversation" in ultima_mensagem:
        print("Rumo ao nó conversation")
        return "CONVERSATION"
    elif "diagnosis" in ultima_mensagem:
        print("Rumo ao nó diagnosis")
        return "DIAGNOSIS"

def anamnese_agent(state: GraphState) -> GraphState:
    print("Entrou no nó paciente simulado")
    print(state["messages"])
    print("-1111111111111")
    print(state["messages"][-1].content)
    print("-2222222222222")
    print(state["messages"][-2].content)
    print(type(state["messages"][-2].content))
    print("########################RAG########################")
    rag_context = retriever.invoke(state["messages"][-2].content[-1]['text'])
    print(rag_context)
    print(type(rag_context))
    rag_context = "\n".join([doc.page_content for doc in rag_context])
    print("RAG CONTEXT:")
    print(rag_context)
    
    prompt = build_anamnese_agent_prompt(
        contexto_rag=rag_context,
        pergunta_medico=state["messages"][-2].content[-1]['text'])
    
    messages = [
        SystemMessage(content=prompt),
        *state["messages"]
    ]

    print("Prompt do paciente simulado:")
    print(prompt)
    response = llm.invoke(messages)
    
    print("Resposta do paciente simulado:")
    print(response.content)
    

    return {
        "messages": [response]
    }

def exam_agent(state: GraphState) -> GraphState:
    print("Entrou no nó exame agente")
    prompt = build_exam_agent_prompt(state["messages"][-1].content)
    
    messages = [
        SystemMessage(content=prompt),
        *state["messages"]
    ]

    response = llm.invoke(messages)
    
    return {
        "messages": [response]
    }
    
def conversation_agent(state: GraphState) -> GraphState:
    print("Entrou no nó conversation agente")
    
    prompt = build_conversation_agent_prompt(state["messages"][-1].content, state["patient_general_data"])
    
    messages = [
        SystemMessage(content=prompt),
        *state["messages"]
    ]

    response = llm.invoke(messages)
    
    return {
        "messages": [response]
    }
    
def diagnosis_agent(state: GraphState) -> GraphState:
    print("Entrou no nó diagnóstico agente")
    
    prompt = build_diagnosis_agent_prompt(state["messages"][-2].content, state["diagnosis"])
    
    print("Prompt do diagnóstico agente:")
    print(prompt)
    
    messages = [
        SystemMessage(content=prompt),
        *state["messages"]
    ]

    response = llm.invoke(messages)
    
    return {
        "messages": [response]
    }
 
def get_next_node_diagnose(state: GraphState) -> str:
    print("Analisando para qual nó ir a seguir...")
    ultima_mensagem = state["messages"][-1].content.lower()
    print(ultima_mensagem)
    if "certo" in ultima_mensagem:
        print("Rumo ao nó EVALUATOR")
        return "DIAGNOSIS_EVALUATOR"
    elif "errado" in ultima_mensagem:
        print("Rumo ao nó ANAMENESE")
        return "ERRADO"
    
def diagnosis_evaluator_agent(state: GraphState) -> GraphState:
    print("Entrou no nó diagnóstico avaliador agente")
    
    prompt = build_diagnosis_evaluator_agent_prompt(state["messages"][-1].content, state["diagnosis"])
    
    print("Prompt do diagnóstico avaliador agente:")
    print(prompt)
    
    messages = [
        SystemMessage(content=prompt),
        *state["messages"]
    ]

    response = llm.invoke(messages)
    
    return {
        "messages": [response]
    }

builder = StateGraph(GraphState)
builder.add_node("anamnese", anamnese_agent)
builder.add_node("supervisor", supervisor_node)
builder.add_node("exam", exam_agent)
builder.add_node("conversation", conversation_agent)
builder.add_node("diagnosis", diagnosis_agent)
builder.add_node("diagnosis_evaluator", diagnosis_evaluator_agent)
builder.add_conditional_edges(
    "supervisor",
    get_next_node,
    {
        "EXAM": "exam",
        "ANAMNESE": "anamnese",
        "CONVERSATION": "conversation",
        "DIAGNOSIS": "diagnosis"
    }
)

builder.add_conditional_edges(
    "diagnosis",
    get_next_node_diagnose,
    {
        "DIAGNOSIS_EVALUATOR": "diagnosis_evaluator",
        "ERRADO": END
    }
)
builder.add_edge(START, "supervisor")
builder.add_edge("anamnese", END)
builder.add_edge("exam", END)
builder.add_edge("conversation", END)
graph = builder.compile()

# --------------------
# Runtime
# --------------------
# config = {
#     "configurable": {
#         "thread_id": "consulta-001"
#     }
# }

# # while True:
#     user_input = input("Médico: ")
#     if user_input.lower() in ["exit", "quit"]:
#         break

#     result = graph.invoke(
#         {
#             "messages": [HumanMessage(content=user_input)]
#         },
#         config=config
#     )

#     print("Paciente Simulado:", result["messages"][-1].content)
