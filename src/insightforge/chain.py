"""RAG chain with conversational memory for the BI assistant."""

from __future__ import annotations

from operator import itemgetter
from typing import Any, Dict, List

from langchain_core.documents import Document
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import RunnablePassthrough
from langchain_openai import ChatOpenAI

from insightforge.config import OPENAI_API_KEY, OPENAI_MODEL
from insightforge.kb import MetricDoc, load_docs
from insightforge.retriever import StatsRetriever

_SYSTEM_PROMPT = """\
You are InsightForge, an AI-powered Business Intelligence assistant.

RULES:
- Answer ONLY based on the retrieved statistics provided below.
- If the data does not contain the answer, say so honestly.
- Include specific numbers, percentages, and comparisons when available.
- When discussing trends, reference the actual time periods and values.
- Keep answers concise but thorough.

RETRIEVED DATA:
{context}
"""


def _format_docs(docs: List[Document]) -> str:
    """Join retrieved documents into a single context string."""
    return "\n".join(f"- {d.page_content}" for d in docs)


def build_chain(
    docs: List[MetricDoc] | None = None,
) -> tuple[Any, StatsRetriever]:
    """Create the RAG chain with memory support.

    Returns (chain, retriever) so the Streamlit app can invoke either.
    """
    if docs is None:
        docs = load_docs()

    retriever = StatsRetriever(docs=docs)

    llm = ChatOpenAI(
        api_key=OPENAI_API_KEY,
        model=OPENAI_MODEL,
        temperature=0.1,
    )

    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", _SYSTEM_PROMPT),
            MessagesPlaceholder("chat_history"),
            ("human", "{question}"),
        ]
    )

    chain = (
        {
            "context": itemgetter("question") | retriever | _format_docs,
            "chat_history": itemgetter("chat_history"),
            "question": itemgetter("question"),
        }
        | prompt
        | llm
        | StrOutputParser()
    )

    return chain, retriever


def ask(
    chain: Any,
    question: str,
    chat_history: List[Dict[str, str]] | None = None,
) -> str:
    """Invoke the chain with a question and optional chat history.

    chat_history should be a list of {"role": "user"|"assistant", "content": "..."}.
    """
    messages = []
    for msg in chat_history or []:
        if msg["role"] == "user":
            messages.append(HumanMessage(content=msg["content"]))
        else:
            messages.append(AIMessage(content=msg["content"]))

    return chain.invoke(
        {
            "question": question,
            "chat_history": messages,
        }
    )
