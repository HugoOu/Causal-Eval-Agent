import os
from langchain_community.document_loaders import PyPDFLoader # Python 读 PDF
from langchain_text_splitters import RecursiveCharacterTextSplitter # 将文本分断
from langchain_openai import OpenAIEmbeddings # 将被分断的各个文本映射为词向量
from langchain_community.vectorstores import FAISS # 将词向量保存为向量索引 (Vector Index)


def build_db():
    print("开始构建 RAG 知识库...")
    docs = [] # LangChain.Document (attr: page_content, metadata)
    report_dir = "data/reports_laolihai"

    # 1. 遍历并加载 PDF 研报
    for filename in os.listdir(report_dir): # os 是 Python 内置的操作系统接口库，os.listdir() 返回名称列表 list(str)
        if filename.endswith(".pdf"): # filename: str, str.endswith() 检查后缀
            file_path = os.path.join(report_dir, filename)
            print(f"正在读取：{filename}")

            # 使用 PyPDFLoader 读取研报
            loader = PyPDFLoader(file_path) # LangChain 文档加载器类
            docs.extend(loader.load()) # loader.load() 逐页解析，返回 List(Document)

    if not docs:
        print("未在 data/reports_laolihai 目录下找到 PDF 文件！")
        return

    # 2. 文本切块 (Chunking)
    # 使用 RecursiveCharacterTextSplitter 进行文本切块
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=100
    ) # Splitter 按照分隔符等级依次切分，chunk_size 为每个文本块的最大长度，chunk_overlap 为相隔两块之间重叠字符数 (RAG)
    splits = text_splitter.split_documents(docs)
    # split_documents(): 接受 List[Document]，保留 metadata，输出切分后的小 Document list
    # split_text(): 切分 List[str]
    print(f"共切分为 {len(splits)} 个文本块")

    # 3. 向量化并存储
    # 使用 OpenAIEmbeddings 将文本块向量化，并存入本地的 FAISS 向量数据库
    ali_api_key = os.environ.get("DASHSCOPE_API_KEY")

    embeddings = OpenAIEmbeddings(
        api_key=ali_api_key,
        base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
        model="text-embedding-v4",
        check_embedding_ctx_length=False, # False OpenAI tiktoken，直接发送文本
        chunk_size=10, # 并发请求的批处理大小 (Batch Size)
    )
    vectorstore = FAISS.from_documents(splits, embeddings)
    # splits (list) -> embeddings (text-embedding-v4)
    # text-embedding-v4 将每一段自然语言文本映射为一个高维向量
    # vectors -> FAISS (Facebook AI Similarity Search)，建立一个高效的树状或图状索引

    # 保存至本地路径
    vectorstore.save_local("faiss_index")
    print("向量数据库已成功保存到本地 'faiss_index' 文件夹！")


if __name__ == "__main__":
    build_db()