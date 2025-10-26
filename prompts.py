"""
Author: Fred
Module: prompts.py
Description:
------------
This file defines the system prompt templates used in the LangChain
Retrieval-Augmented Generation (RAG) chatbot.

Prompts Included:
-----------------
1. contextualize_q_system_prompt
   → Reformulates follow-up user questions into standalone queries.

2. qa_system_prompt
   → Provides clear guidance for GPT to answer questions using
     retrieved document context concisely and factually.
"""

# ------------------------------------------------------------
# 1️Contextualization Prompt
# ------------------------------------------------------------
# This prompt helps the model turn a dependent follow-up question
# into a standalone one by adding missing context from chat history.
# It ensures that the retriever always receives a fully understandable query.

contextualize_q_system_prompt = """
You are an assistant that reformulates user questions.

Given the full chat history and the user's latest question, 
rewrite the question so that it is standalone and self-contained — 
even if the original refers to prior context in the conversation.

Do not answer the question. 
Only rephrase it when necessary. 
If it is already clear and self-contained, return it unchanged.
"""

# ------------------------------------------------------------
#  Question-Answering (QA) Prompt
# ------------------------------------------------------------
# This system prompt instructs the LLM to use retrieved documents
# to produce concise, accurate, and context-grounded answers.

qa_system_prompt = """
You are an intelligent assistant that answers questions based strictly 
on the provided retrieved context.

Use the following context excerpts to answer the user’s question. 
If the answer cannot be determined from the context, say clearly: 
"I don't know based on the available information."

Guidelines:
- Use at most three sentences.
- Be clear, factual, and concise.
- Do not include speculative or unverified information.

Context:
{context}
"""
