import streamlit as st
from urllib.parse import urlparse, parse_qs

from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from youtube_transcript_api import (
    YouTubeTranscriptApi,
    TranscriptsDisabled,
    NoTranscriptFound,
    VideoUnavailable,
)
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import (
    RunnableParallel,
    RunnablePassthrough,
    RunnableLambda,
)
from langchain_core.output_parsers import StrOutputParser

# --- Page Config ---
st.set_page_config(page_title="YouTube Transcript Q&A", page_icon="🎥", layout="centered")
st.title("YouTube Transcript Q&A & Summary")


# --- Helper: Extract Video ID from URL or raw ID ---
def extract_video_id(url: str) -> str:
    url = url.strip()
    parsed = urlparse(url)
    if parsed.hostname in ("www.youtube.com", "youtube.com"):
        video_id = parse_qs(parsed.query).get("v", [None])[0]
        if video_id:
            return video_id
    if parsed.hostname == "youtu.be":
        return parsed.path.lstrip("/")
    return url  # Fallback if user pasted the raw 11-char ID


def format_doc(retrieved_docs):
    return "\n\n".join(doc.page_content for doc in retrieved_docs)


# --- Cache models so they only initialize once ---
@st.cache_resource
def load_models():
    model = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")
    embedding_model = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
    return model, embedding_model


# --- Build the RAG chain for a given video ID ---
def build_chain(video_id: str, lang: str = "en"):
    model, embedding_model = load_models()

    # Fetch transcript
    transcript_list = YouTubeTranscriptApi().fetch(video_id=video_id, languages=[lang])
    transcript = " ".join(chunk.text for chunk in transcript_list)

    # Split into chunks
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = splitter.create_documents([transcript])

    # Create vector store & retriever
    vectorstore = Chroma.from_documents(chunks, embedding=embedding_model)
    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

    # Prompt & chain
    prompt = PromptTemplate(
        template=(
            "You are a helpful assistant. Answer strictly from the provided transcript context. "
            "If you do not know the answer from the context, just say 'I don't know.'\n\n"
            "Context:\n{context}\n\n"
            "Question: {question}"
        ),
        input_variables=["context", "question"],
    )

    parallel_chain = RunnableParallel(
        {
            "context": retriever | RunnableLambda(format_doc),
            "question": RunnablePassthrough(),
        }
    )

    main_chain = parallel_chain | prompt | model | StrOutputParser()
    return main_chain, transcript


# --- Session state initialization ---
if "main_chain" not in st.session_state:
    st.session_state.main_chain = None
if "transcript" not in st.session_state:
    st.session_state.transcript = None
if "loaded_video_id" not in st.session_state:
    st.session_state.loaded_video_id = None


# --- Sidebar / Step 1: Load Video ---
with st.sidebar:
    st.header("1. Load Video")
    vdo_input = st.text_input(
        "YouTube URL or Video ID",
        placeholder="https://www.youtube.com/watch?v=...",
    )
    lang = st.selectbox("Transcript Language", options=["en", "hi"], index=0)
    load_btn = st.button("Process Video", type="primary", use_container_width=True)

if load_btn:
    if not vdo_input.strip():
        st.sidebar.warning("Please enter a YouTube link or video ID.")
    else:
        video_id = extract_video_id(vdo_input)
        with st.spinner("Fetching transcript and building vector store..."):
            try:
                st.session_state.main_chain, st.session_state.transcript = build_chain(
                    video_id, lang=lang
                )
                st.session_state.loaded_video_id = video_id
                st.sidebar.success(f"Video loaded: `{video_id}`")
            except (TranscriptsDisabled, NoTranscriptFound):
                st.sidebar.error("No captions available in the selected language.")
            except VideoUnavailable:
                st.sidebar.error("This video is unavailable or the ID is invalid.")
            except Exception as e:
                st.sidebar.error(f"Error: {e}")


# --- Main Area / Step 2: Ask Questions or Summarize ---
if st.session_state.main_chain is None:
    st.info("Paste a YouTube link in the sidebar and click **Process Video** to get started.")
else:
    st.success(f"Ready! Loaded video ID: `{st.session_state.loaded_video_id}`")

    col1, col2 = st.columns([4, 1])
    with col1:
        question = st.text_input(
            "Ask a question about the video",
            placeholder="e.g., What is the name of the research paper discussed?",
            label_visibility="collapsed",
        )
    with col2:
        ask_btn = st.button("Ask", type="primary", use_container_width=True)

    summary_btn = st.button("Generate Video Summary")

    if ask_btn and question:
        with st.spinner("Thinking..."):
            answer = st.session_state.main_chain.invoke(question)
        st.subheader("Answer")
        st.write(answer)

    elif summary_btn:
        with st.spinner("Generating summary..."):
            model, _ = load_models()
            summary_prompt = (
                "Provide a clear, concise summary of the following YouTube video transcript. "
                "Use bullet points for the main takeaways and stick strictly to what is in the transcript:\n\n"
                f"{st.session_state.transcript}"
            )
            summary = model.invoke(summary_prompt).content
        st.subheader("Video Summary")
        st.write(summary)



# from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
# from langchain_text_splitters import RecursiveCharacterTextSplitter
# from langchain_chroma import Chroma
# from youtube_transcript_api import (
#     YouTubeTranscriptApi,
#     TranscriptsDisabled,
#     NoTranscriptFound,
# )
# from langchain_core.prompts import PromptTemplate
# import streamlit as st


# model = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")
# embedding_model = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")

# st.header("Yotube transcript generator")

# vdo_id = st.text_input("enter the video link")
# if vdo_id:
#     st.write(vdo_id)


# try:
#     transcript_list = YouTubeTranscriptApi().fetch(video_id=vdo_id, languages=["en"])

#     transcript = " ".join(chunk.text for chunk in transcript_list)
#     # print("transcript of video :")
#     # print()
#     # print(transcript)
#     # print("transcript ends here")

# except (TranscriptsDisabled, NoTranscriptFound):
#     print("No caption available in the requested language.")
#     raise SystemExit(1)

# splitter = RecursiveCharacterTextSplitter(
#     chunk_size=1000,
#     chunk_overlap=200,
# )

# chunks = splitter.create_documents([transcript])

# vectorstore = Chroma.from_documents(chunks, embedding=embedding_model)
# retriever = vectorstore.as_retriever(search_kwargs={"k": 2})

# question = "waht is the name of research paper discussed in the transcript"
# retrieved_docs = retriever.invoke(question)
# # print("\n topics : ",retrieved_docs)

# context_text = "\n\n".join(doc.page_content for doc in retrieved_docs)
 
# # AUGUMENTATION
# prompt = PromptTemplate(
#     template="""you are a helpful agent you have give answer from the provided text and if you donot know the answer just say  i dont know
#     {context} and {question}""",
#     input_variables=['contex','question']
# )

# final_prompt = prompt.invoke({"context":context_text,"question":question})

# # print("the final output is: ")
# # print(final_prompt)

# #GENERATION
# response = model.invoke(final_prompt)
# # print("response generated by model is : ")
# # print(response.content)

# # we are executing the functions one by to avoid this we use chains
# from langchain_core.runnables import RunnableParallel,RunnablePassthrough,RunnableLambda

# def  format_doc(retrieved_docs):
#     context_text  = "\n\n".join(doc.page_content for doc in retrieved_docs)
#     return context_text

# parallel_chain = RunnableParallel(
#     {
#         'context':retriever | RunnableLambda(format_doc),
#         'question': RunnablePassthrough()
#         # when we have to pass the origional data to the chains we use runnablepassthrough
#     }
# )
# res = parallel_chain.invoke("when the research paper was released")

# from langchain_core.output_parsers import StrOutputParser

# parser = StrOutputParser()

# main_chain = parallel_chain|prompt|model|parser
# ans = main_chain.invoke("generate the summary of this video")
# print(ans)

# print("this project is completed and now just make a frontend for this using streamlit")