"""
FinanceGPT - Truly Generic RAG with Gemini
Works with ANY PDF, ANY company, ANY question.
"""

import PyPDF2
from sentence_transformers import SentenceTransformer
import chromadb
from chromadb.utils import embedding_functions
import google.generativeai as genai
import logging
import re

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ============================================================
# GEMINI API - PUT YOUR ACTUAL KEY HERE
# ============================================================
GEMINI_API_KEY = "REPLACE WITH YOUR ACTUAL GEMINI API KEY" 

# Configure Gemini
genai.configure(api_key=GEMINI_API_KEY)
gemini_model = genai.GenerativeModel('models/gemini-2.5-flash')
logger.info("Gemini model loaded")

# ============================================================
# LOCAL COMPONENTS
# ============================================================

embedding_model = SentenceTransformer('all-MiniLM-L6-v2')

client = chromadb.PersistentClient(path="./chroma_db")
collection = client.get_or_create_collection(
    name="financial_docs",
    embedding_function=embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name="all-MiniLM-L6-v2"
    )
)


def extract_text_from_pdf(pdf_file):
    """Extract text from PDF."""
    reader = PyPDF2.PdfReader(pdf_file)
    pages = []
    for i, page in enumerate(reader.pages):
        page_text = page.extract_text()
        if page_text and page_text.strip():
            pages.append({"text": page_text, "page_num": i + 1})
    return pages


def chunk_text(pages, chunk_size=500, overlap=100):
    """Chunk text with overlap."""
    chunks = []
    for page in pages:
        text = page["text"]
        page_num = page["page_num"]
        words = text.split()
        
        for i in range(0, len(words), chunk_size - overlap):
            chunk_words = words[i:i + chunk_size]
            chunk = " ".join(chunk_words)
            if chunk.strip():
                chunks.append({"text": chunk, "page_num": page_num})
    return chunks


def index_document(pdf_file, doc_id: str) -> int:
    """Index document."""
    pages = extract_text_from_pdf(pdf_file)
    if not pages:
        return 0

    chunks = chunk_text(pages)
    if not chunks:
        return 0

    for i, chunk in enumerate(chunks):
        collection.add(
            documents=[chunk["text"]],
            ids=[f"{doc_id}_{i}"],
            metadatas=[{
                "source": doc_id,
                "chunk_index": i,
                "page_num": chunk["page_num"]
            }]
        )

    logger.info(f"Indexed {len(chunks)} chunks")
    return len(chunks)


def search(query: str, top_k: int = 10):
    """Semantic search - increased to 10 for better coverage."""
    results = collection.query(query_texts=[query], n_results=top_k)
    documents = results["documents"][0] if results["documents"] else []
    metadatas = results["metadatas"][0] if results["metadatas"] else []
    return documents, metadatas


def generate_answer(query: str, context_chunks: list):
    """
    Generic answer generation using Gemini.
    """
    if not context_chunks:
        return {
            "answer": "No relevant information found.",
            "confidence": 0.0,
            "found": False
        }

    # Combine ALL retrieved chunks (not just first few)
    combined_context = "\n\n---\n\n".join(context_chunks[:8])
    
    # Limit context length (Gemini has large limit)
    if len(combined_context) > 8000:
        combined_context = combined_context[:8000]
    
    # Intelligent prompt that guides Gemini to find indirect answers
    prompt = f"""You are a financial document analyst. Answer the question using ONLY the information in the CONTEXT below.

CONTEXT:
{combined_context}

QUESTION: {query}

GUIDELINES:
1. If the question asks for a person's name (like "who is the CEO", "who is the chairman", "who is the president"), look for:
   - Signature blocks where people sign with their titles
   - "Board of Directors" lists
   - Sections with titles like "Chairman", "President", "CEO", "Chief Executive"
   
2. If the answer is a number, include the units (€, $, million, billion, %)

3. Be concise. Give ONLY the answer, no explanations.

ANSWER:"""
    
    try:
        response = gemini_model.generate_content(prompt)
        answer = response.text.strip()
        answer = answer.replace("ANSWER:", "").strip()
        
        # Check if answer is useful
        if answer and len(answer) > 3 and "couldn't find" not in answer.lower() and "not provide" not in answer.lower():
            # Clean up any remaining artifacts
            if len(answer) > 500:
                answer = answer[:500] + "..."
            return {
                "answer": answer,
                "confidence": 0.85,
                "found": True
            }
    except Exception as e:
        logger.error(f"Gemini error: {e}")
    
    # Generic fallback: find sentences containing title-related keywords
    sentences = re.split(r'[.!?]', combined_context)
    query_lower = query.lower()
    
    # Determine what type of answer we're looking for
    if any(word in query_lower for word in ['ceo', 'chairman', 'president', 'director', 'executive']):
        # Look for name patterns in sentences
        name_pattern = re.compile(r'([A-Z][a-z]+ [A-Z][a-z]+ [A-Z][a-z]+|[A-Z][a-z]+ [A-Z][a-z]+)')
        
        best_sentences = []
        for sent in sentences:
            sent = sent.strip()
            if len(sent) < 15:
                continue
            
            # Check if sentence contains title words AND a name
            has_title = any(t in sent.lower() for t in ['ceo', 'chairman', 'president', 'director', 'executive'])
            has_name = bool(name_pattern.search(sent))
            
            if has_title and has_name:
                best_sentences.append(sent)
        
        if best_sentences:
            return {
                "answer": best_sentences[0],
                "confidence": 0.7,
                "found": True
            }
    
    # Generic keyword matching
    stop_words = {'what', 'when', 'where', 'who', 'why', 'how', 'does', 'did', 'is', 'are', 
                  'the', 'a', 'an', 'of', 'in', 'on', 'at', 'for', 'to', 'with', 'by', 'from',
                  'was', 'were', 'has', 'have', 'be', 'been', 'and', 'or', 'but'}
    
    key_words = [w.lower() for w in query.split() if w.lower() not in stop_words and len(w) > 3]
    
    best_sentence = None
    best_score = 0
    
    for sent in sentences:
        sent = sent.strip()
        if len(sent) < 10:
            continue
        sent_lower = sent.lower()
        score = sum(1 for kw in key_words if kw in sent_lower)
        
        if score > best_score:
            best_score = score
            best_sentence = sent
    
    if best_sentence:
        best_sentence = re.sub(r'\s+', ' ', best_sentence)
        return {
            "answer": best_sentence[:500],
            "confidence": 0.5,
            "found": True
        }
    
    return {
        "answer": f"Found relevant section:\n\n{context_chunks[0][:500]}...",
        "confidence": 0.0,
        "found": True
    }


def clear_database() -> bool:
    """Clear the database."""
    try:
        client.delete_collection("financial_docs")
        global collection
        collection = client.get_or_create_collection(
            name="financial_docs",
            embedding_function=embedding_functions.SentenceTransformerEmbeddingFunction(
                model_name="all-MiniLM-L6-v2"
            )
        )
        return True
    except Exception as e:
        logger.error(f"Error clearing: {e}")
        return False