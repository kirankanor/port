from pathlib import Path
from typing import Literal

from langchain_community.document_loaders import (
    PyMuPDFLoader , 
    PDFPlumberLoader ,
    Docx2txtLoader ,
    TextLoader ,
    CSVLoader ,
    JSONLoader
)
from langchain_core.documents import Document


# ======== Type aliases ======== #

PdfLoaderType = Literal["pymupdf", "pdfplumber"]


# ======== PDF ======== #

def parse_pdf(
    path: Path,
    loader: PdfLoaderType = "pymupdf",
) -> list[Document]:
    """
    Parse a PDF file using either PyMuPDF or PDFPlumber.

    Args:
        path:   Path to the PDF file.
        loader: Which loader to use — 'pymupdf' (default) or 'pdfplumber'.

    Returns:
        List of Documents, one per page.
    """
    loader_map = {
        "pymupdf":     PyMuPDFLoader,
        "pdfplumber":  PDFPlumberLoader,
    }

    if loader not in loader_map:
        raise ValueError(f"Unknown PDF loader '{loader}'. Choose from: {list(loader_map)}")

    loader_instance = loader_map[loader](str(path))
    return loader_instance.load()


# ======== DOCX ======== #

def parse_docx(path: Path) -> list[Document]:
    """
    Parse a .docx file using Docx2txtLoader.

    Args:
        path: Path to the .docx file.

    Returns:
        List of Documents (typically one Document for the whole file).
    """
    loader = Docx2txtLoader(str(path))
    return loader.load()


# ======== TXT / Markdown ======== #

def parse_txt(path: Path, encoding: str = "utf-8") -> list[Document]:
    """
    Parse a plain text or markdown file using TextLoader.

    Args:
        path:     Path to the .txt or .md file.
        encoding: File encoding (default: utf-8).

    Returns:
        List of Documents (one Document for the whole file).
    """
    loader = TextLoader(str(path), encoding=encoding)
    return loader.load()


# ======== CSV ======== #

def parse_csv(
    path: Path,
    source_column: str | None = None,
) -> list[Document]:
    """
    Parse a CSV file using CSVLoader — each row becomes one Document.

    Args:
        path:          Path to the .csv file.
        source_column: Optional column name to use as the Document source metadata.
                       If None, the file path is used.

    Returns:
        List of Documents, one per row.
    """
    kwargs = {"file_path": str(path)}
    if source_column:
        kwargs["source_column"] = source_column

    loader = CSVLoader(**kwargs)
    return loader.load()


# ======== JSON ======== #

def parse_json(
    path: Path,
    jq_schema: str = ".",
    text_content: bool = False,
) -> list[Document]:
    """
    Parse a JSON file using JSONLoader.

    Args:
        path:         Path to the .json file.
        jq_schema:    jq filter to extract content. Defaults to '.' (entire file).
                      Examples:
                        '.'          — whole file as one Document
                        '.[]'        — each top-level array item as a Document
                        '.[].text'   — extract the 'text' field from each item
        text_content: If True, treats the extracted value as plain text directly.
                      If False (default), JSON is serialised to string.

    Returns:
        List of Documents.
    """
    loader = JSONLoader(
        file_path=str(path),
        jq_schema=jq_schema,
        text_content=text_content,
    )
    return loader.load()


# ======== Dispatcher ======== #

def parse_file(
    path: Path,
    pdf_loader: PdfLoaderType = "pymupdf",
    csv_source_column: str | None = None,
    json_jq_schema: str = ".",
    json_text_content: bool = False,
    txt_encoding: str = "utf-8",
) -> list[Document]:
    """
    Auto-detect file type by extension and route to the correct parser.

    Supported extensions:
        .pdf            → parse_pdf
        .docx           → parse_docx
        .txt / .md      → parse_txt
        .csv            → parse_csv
        .json           → parse_json

    Args:
        path:               Path to the file.
        pdf_loader:         PDF loader choice — 'pymupdf' or 'pdfplumber'.
        csv_source_column:  Optional source column for CSVLoader.
        json_jq_schema:     jq schema for JSONLoader.
        json_text_content:  text_content flag for JSONLoader.
        txt_encoding:       Encoding for TextLoader.

    Returns:
        List of Documents.

    Raises:
        ValueError: If the file extension is not supported.
    """
    path = Path(path)
    ext = path.suffix.lower()

    if ext == ".pdf":
        return parse_pdf(path, loader=pdf_loader)

    elif ext == ".docx":
        return parse_docx(path)

    elif ext in {".txt", ".md"}:
        return parse_txt(path, encoding=txt_encoding)

    elif ext == ".csv":
        return parse_csv(path, source_column=csv_source_column)

    elif ext == ".json":
        return parse_json(
            path,
            jq_schema=json_jq_schema,
            text_content=json_text_content,
        )

    else:
        raise ValueError(
            f"Unsupported file extension '{ext}'. "
            f"Supported: .pdf, .docx, .txt, .md, .csv, .json"
        )




