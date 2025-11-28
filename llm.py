from langchain_huggingface import ChatHuggingFace, HuggingFacePipeline
import streamlit as st
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

import os

os.environ['HF_HOME'] = 'D:/huggingface_cache'

llm = HuggingFacePipeline.from_model_id(
    model_id="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    task="text-generation",
    pipeline_kwargs=dict(
        temperature=0.5,
        max_new_tokens=100
    )
)

model = ChatHuggingFace(llm=llm)

prompt1 = PromptTemplate(
    template='Generate a detailed report on {topic}',
    input_variables=['topic']
)

prompt2 = PromptTemplate(
    template='Generate a 5 pointer summary from the following text \n {text}',
    input_variables=['text']
)

parser = StrOutputParser()

chain = prompt1 | model | parser | prompt2 | model |parser
# result = chain.invoke({'topic': 'Climate Change'})
# print(result)

# Streamlit UI
st.title("Report & Summary Generator")
# st.write("Generate a detailed report and summary using TinyLlama 🚀")

topic = st.text_input("Enter a topic:", "Climate Change")

if st.button("summarize"):
    with st.spinner("Generating..."):
        result = chain.invoke({'topic': topic})
    st.subheader("Final Output")
    st.write(result)
