import hashlib
import io
import re
from datetime import date, datetime

import numpy as np
import pandas as pd
import streamlit as st
import ollama
from sentence_transformers import SentenceTransformer

st.set_page_config(page_title="Steel Factory AI Assistant", page_icon="🏭", layout="wide")
st.title("🏭 Steel Factory AI Assistant")
st.caption("Ask questions about production, supply, stock, purchases, dispatch, quality and tool life.")

# Workbook layout: zero-based header row positions verified against the supplied workbook.
HEADER_ROWS = {
    "Summary": 1,
    "R.M Procurment": 1,
    "R.M Requirement": 1,
    " Production Data": 1,
    "Quality Data ": 1,
    "SCM": 1,
    "Day Wise Dis": 1,
    "Tool Life": 1,
    "PURCHASE": 1,
    "DM": 2,
    "Sheet3": 7,
    "Bop stock": 1,
    "scrap": 1,
    "Sheet6": 3,
}
SECOND_HEADER_ROWS = {"Day Wise Dis": 2}


def safe_string(value):
    if value is None:
        return ""
    try:
        if pd.isna(value):
            return ""
    except (TypeError, ValueError):
        pass
    if isinstance(value, (pd.Timestamp, datetime, date)):
        return value.strftime("%Y-%m-%d")
    if isinstance(value, np.generic):
        value = value.item()
    return str(value).strip()


def normalize_text(value):
    value = safe_string(value).lower()
    return re.sub(r"[^a-z0-9]+", " ", value).strip()


def make_unique_headers(headers):
    seen = {}
    result = []
    for index, header in enumerate(headers):
        name = safe_string(header)
        if not name or name.lower() in {"nan", "nat"}:
            name = f"Unnamed_{index + 1}"
        count = seen.get(name, 0) + 1
        seen[name] = count
        if count > 1:
            name = f"{name}_{count}"
        result.append(name)
    return result


def read_workbook(file_bytes):
    excel = pd.ExcelFile(io.BytesIO(file_bytes))
    frames, report = {}, []
    for sheet in excel.sheet_names:
        if sheet in {"Sheet1", "Sheet2", "Sheet5"}:
            report.append((sheet, 0, "Empty or unused sheet"))
            continue
        header_row = HEADER_ROWS.get(sheet, 0)
        # A row cap prevents malformed Excel dimensions (for example Summary's
        # styled million-row range) from consuming excessive memory.
        row_cap = 500 if sheet == "Summary" else 5000
        raw = pd.read_excel(
            io.BytesIO(file_bytes), sheet_name=sheet, header=None, nrows=row_cap
        )
        if raw.empty or header_row >= len(raw):
            report.append((sheet, 0, "Empty sheet or header not found"))
            continue

        headers = raw.iloc[header_row].tolist()
        last_header_row = header_row
        if sheet in SECOND_HEADER_ROWS:
            sub_row = SECOND_HEADER_ROWS[sheet]
            subheaders = raw.iloc[sub_row].tolist() if sub_row < len(raw) else []
            combined, current_date = [], ""
            for i, base in enumerate(headers):
                base_text = safe_string(base)
                sub_text = safe_string(subheaders[i]) if i < len(subheaders) else ""
                # Merged date headings are blank after the first cell; carry date across.
                parsed_date = pd.to_datetime(base, errors="coerce")
                if pd.notna(parsed_date):
                    current_date = parsed_date.strftime("%Y-%m-%d")
                elif re.match(r"^\d{4}-\d{2}-\d{2}", base_text):
                    current_date = base_text[:10]
                if current_date and sub_text:
                    combined.append(f"{current_date} {sub_text}")
                elif base_text and base_text.lower() not in {"nan", "nat"}:
                    combined.append(base_text)
                elif sub_text:
                    combined.append(sub_text)
                else:
                    combined.append(f"Unnamed_{i + 1}")
            headers = combined
            last_header_row = max(last_header_row, sub_row)

        headers = make_unique_headers(headers)
        data = raw.iloc[last_header_row + 1:].copy()
        data.columns = headers
        data = data.dropna(how="all").dropna(axis=1, how="all").reset_index(drop=True)
        # Preserve the original Excel row number for accurate source references.
        data.attrs["excel_row_offset"] = last_header_row + 2
        # Remove section-heading rows (e.g. NMPL- PLANT 1) from structured records.
        frames[sheet] = data
        report.append((sheet, len(data), "Loaded"))
    return frames, report


def column_by_name(df, wanted):
    wanted_norm = normalize_text(wanted)
    for col in df.columns:
        if normalize_text(col) == wanted_norm:
            return col
    return None


def find_item_rows(frames, question):
    """Find the strongest exact part-number or description match in all sheets."""
    qnorm = normalize_text(question)
    numeric_ids = re.findall(r"\b\d{5,}\b", question)
    candidates = []
    for sheet, df in frames.items():
        desc_cols = [c for c in df.columns if "description" in normalize_text(c)]
        part_cols = [c for c in df.columns if "part no" in normalize_text(c) or "part number" in normalize_text(c)]
        for idx, row in df.iterrows():
            for col in desc_cols:
                name = safe_string(row.get(col))
                norm_name = normalize_text(name)
                if norm_name and len(norm_name) >= 4 and norm_name in qnorm:
                    candidates.append((len(norm_name), sheet, idx, name, row))
            for col in part_cols:
                part = safe_string(row.get(col))
                if part and any(part == ident for ident in numeric_ids):
                    display_name = safe_string(row.get(desc_cols[0])) if desc_cols else part
                    candidates.append((10000 + len(part), sheet, idx, display_name or part, row))
    if not candidates:
        return None
    # Prefer the longest matching description; exact part-number match wins.
    candidates.sort(key=lambda item: item[0], reverse=True)
    best = candidates[0]
    # Return the matching item identity; caller selects the appropriate sheet row.
    return {"sheet": best[1], "index": best[2], "name": best[3], "row": best[4]}


def rows_for_item(frames, item):
    """Return rows for the same description/part number across worksheets."""
    if not item:
        return []
    source_row = item["row"]
    source_df = frames[item["sheet"]]
    desc_col = next((c for c in source_df.columns if "description" in normalize_text(c)), None)
    part_col = next((c for c in source_df.columns if "part no" in normalize_text(c) or "part number" in normalize_text(c)), None)
    description = safe_string(source_row.get(desc_col)) if desc_col else ""
    part_no = safe_string(source_row.get(part_col)) if part_col else ""
    result = []
    for sheet, df in frames.items():
        dcol = next((c for c in df.columns if "description" in normalize_text(c)), None)
        pcol = next((c for c in df.columns if "part no" in normalize_text(c) or "part number" in normalize_text(c)), None)
        mask = pd.Series(False, index=df.index)
        if part_no and pcol:
            mask = mask | df[pcol].apply(safe_string).eq(part_no)
        if description and dcol:
            mask = mask | df[dcol].apply(normalize_text).eq(normalize_text(description))
        for idx in df.index[mask]:
            result.append((sheet, idx, df.loc[idx]))
    return result


def format_number(value):
    number = pd.to_numeric(value, errors="coerce")
    if pd.isna(number):
        return safe_string(value)
    if float(number).is_integer():
        return f"{int(number):,}"
    return f"{number:,.2f}".rstrip("0").rstrip(".")


# Explicit question-to-column routes. These use workbook column names, not LLM guesses.
METRICS = [
    {"terms": ["actual supply", "actual supplied", "supplied quantity", "quantity supplied"], "sheet": "SCM", "column": "Actual Supplied Qty", "label": "actual supplied quantity"},
    {"terms": ["balance to supply", "supply balance"], "sheet": "SCM", "column": "Balance to Supply", "label": "balance to supply"},
    {"terms": ["target quantity", "target qty"], "sheet": "SCM", "column": "Target Qty As On Date", "label": "target quantity as on date"},
    {"terms": ["qty produced", "quantity produced", "production quantity", "produced quantity", "total production for this part"], "sheet": " Production Data", "column": "Qty Produced", "label": "quantity produced"},
    {"terms": ["total qty", "total quantity"], "sheet": " Production Data", "column": "Total Qty", "label": "total quantity"},
    {"terms": ["balance production", "production balance"], "sheet": " Production Data", "column": "Balance Production", "label": "balance production"},
    {"terms": ["rejection", "rework", "rejected quantity"], "sheet": "Quality Data ", "column": "Rejection/ Rework", "label": "rejection / rework quantity"},
    {"terms": ["tool life", "shots produced", "total shots"], "sheet": "Tool Life", "column": "Total Shots Produced ", "label": "total shots produced"},
    {"terms": ["total scrap", "scrap quantity"], "sheet": "scrap", "column": "Total Scrap", "label": "total scrap"},
    {"terms": ["bop stock", "bop quantity", "bop parts stock"], "sheet": "Bop stock", "column": "Qty", "label": "BOP stock quantity"},
    {"terms": ["schedule quantity", "schedule qty"], "sheet": "SCM", "column": "Schedule Qty", "label": "schedule quantity"},
]


def match_metric(question):
    q = normalize_text(question)
    for metric in METRICS:
        if any(normalize_text(term) in q for term in metric["terms"]):
            return metric
    return None


def structured_answer(question, frames):
    q = normalize_text(question)
    metric = match_metric(question)
    item = find_item_rows(frames, question)

    # Item-level exact lookup.
    if metric and item:
        df = frames.get(metric["sheet"])
        if df is None:
            return ("The relevant worksheet is not available in this workbook.", [], [])
        col = column_by_name(df, metric["column"])
        if not col:
            return (f"I could not find the '{metric['column']}' column in the {metric['sheet']} worksheet.", [metric["sheet"]], [])
        related = rows_for_item(frames, item)
        target = next(((s, i, r) for s, i, r in related if s == metric["sheet"]), None)
        if target is None:
            return (f"I found **{item['name']}**, but no matching record in the **{metric['sheet']}** worksheet.", [metric["sheet"]], [])
        sheet, idx, row = target
        value = row.get(col)
        if pd.isna(value) or safe_string(value) == "":
            return (f"The {metric['label']} for **{item['name']}** is blank in the workbook.", [sheet], [])
        pcol = next((c for c in df.columns if "part no" in normalize_text(c)), None)
        part = safe_string(row.get(pcol)) if pcol else ""
        answer = f"The {metric['label']} for **{item['name']}** is **{format_number(value)} units**."
        if part:
            answer += f"\n\nPart number: **{part}**."
        answer += f"\n\nSource: **{sheet.strip()}** worksheet, **{col}** column."
        excel_row = int(idx) + int(df.attrs.get("excel_row_offset", 2))
        hit = {"sheet": sheet.strip(), "row": excel_row, "text": f"Description: {item['name']}\n{col}: {safe_string(value)}"}
        return answer, [sheet.strip()], [hit]

    # BOP stock lookups use a separate part-number format and description column.
    if ("bop" in q or "bop stock" in q) and item:
        return None

    # Whole-sheet aggregate requests are calculated from the complete column.
    aggregate_routes = [
        ("total production", " Production Data", "Qty Produced", "total production quantity"),
        ("total actual supply", "SCM", "Actual Supplied Qty", "total actual supplied quantity"),
        ("total supplied", "SCM", "Actual Supplied Qty", "total actual supplied quantity"),
        ("total bop stock", "Bop stock", "Qty", "total BOP stock quantity"),
        ("total scrap", "scrap", "Total Scrap", "total scrap"),
    ]
    for phrase, sheet, col_name, label in aggregate_routes:
        if phrase in q and not item:
            df = frames.get(sheet)
            col = column_by_name(df, col_name) if df is not None else None
            if col:
                values = pd.to_numeric(df[col], errors="coerce").dropna()
                total = values.sum()
                return (f"The {label} recorded in the workbook is **{format_number(total)}**.\n\nSource: **{sheet.strip()}** worksheet, **{col}** column. Rows with blank or non-numeric values were excluded.", [sheet.strip()], [{"sheet": sheet.strip(), "row": "all data rows", "text": f"Sum of {col}: {format_number(total)}"}])

    # Supplier listing is a deterministic list operation.
    if "supplier" in q and not item:
        suppliers = []
        for sheet, col_name in [("PURCHASE", "Customer / Supplier Name"), ("DM", "RM Supplier Name")]:
            df = frames.get(sheet)
            col = column_by_name(df, col_name) if df is not None else None
            if col:
                suppliers.extend([safe_string(v) for v in df[col].dropna() if safe_string(v)])
        unique = sorted(set(suppliers), key=str.lower)
        if unique:
            answer = "Suppliers recorded in the workbook:\n\n" + "\n".join(f"- {name}" for name in unique)
            return answer, ["PURCHASE", "DM"], [{"sheet": "PURCHASE / DM", "row": "supplier list", "text": "\n".join(unique)}]

    return None


@st.cache_resource(show_spinner="Loading local embedding model...")
def get_embedding_model():
    return SentenceTransformer("all-MiniLM-L6-v2")


def row_to_text(sheet, row_number, row):
    parts = [f"Worksheet: {sheet.strip()}", f"Data row: {row_number}"]
    for col, value in row.items():
        text = safe_string(value)
        if text:
            parts.append(f"{col}: {text}")
    return "\n".join(parts)


def build_documents(frames):
    docs = []
    for sheet, df in frames.items():
        for idx, row in df.iterrows():
            # Ignore plant-heading rows that contain no part number or description.
            text = row_to_text(sheet, idx + 1, row)
            if len(text.splitlines()) <= 2:
                continue
            excel_row = idx + int(df.attrs.get("excel_row_offset", 2))
            docs.append({"text": text, "sheet": sheet.strip(), "row": excel_row})
    return docs


@st.cache_resource(show_spinner="Building workbook search index...")
def build_vectors(file_hash, texts):
    model = get_embedding_model()
    return model.encode(texts, batch_size=64, show_progress_bar=False,
                        convert_to_numpy=True, normalize_embeddings=True)


def retrieve(question, documents, vectors, top_k=4):
    model = get_embedding_model()
    qvec = model.encode([question], convert_to_numpy=True, normalize_embeddings=True)[0]
    scores = np.dot(vectors, qvec)
    q_tokens = set(normalize_text(question).split())
    for i, doc in enumerate(documents):
        doc_tokens = set(normalize_text(doc["text"]).split())
        overlap = len(q_tokens & doc_tokens)
        scores[i] += min(overlap * 0.025, 0.15)
    # Restrict fallback search to a relevant worksheet group when intent is apparent.
    q = normalize_text(question)
    preferred = None
    routes = [
        (("production", "produced"), ["Production Data"]),
        (("quality", "rejection", "rework"), ["Quality Data"]),
        (("actual supply", "supplied", "dispatch"), ["SCM", "Day Wise Dis"]),
        (("bop",), ["Bop stock"]),
        (("scrap",), ["scrap"]),
        (("tool life", "shots"), ["Tool Life"]),
        (("purchase", "supplier", "invoice"), ["PURCHASE", "DM"]),
        (("raw material", "rm requirement", "procurement"), ["R.M Procurment", "R.M Requirement"]),
    ]
    for terms, sheets in routes:
        if any(term in q for term in terms):
            preferred = sheets
            break
    if preferred:
        allowed = [i for i, d in enumerate(documents) if any(s.lower() in d["sheet"].lower() for s in preferred)]
        if allowed:
            ranked = sorted(allowed, key=lambda i: scores[i], reverse=True)[:top_k]
        else:
            ranked = np.argsort(scores)[::-1][:top_k]
    else:
        ranked = np.argsort(scores)[::-1][:top_k]
    return [{**documents[i], "score": float(scores[i])} for i in ranked]


def answer_with_ai(question, documents, vectors, model_name):
    hits = retrieve(question, documents, vectors)
    if not hits:
        return "I could not find relevant information in the uploaded workbook.", [], []
    context = "\n\n".join(
        f"[Worksheet: {h['sheet']} | Row: {h['row']}]\n{h['text']}" for h in hits
    )
    system = """You answer questions using ONLY the supplied steel-factory workbook records.
Give a concise direct answer. Do not list every retrieved record or every worksheet.
Use a number only if it appears in the supplied records. Do not calculate totals,
averages, rankings or date ranges from this small retrieved sample. If the evidence
is insufficient or ambiguous, say exactly what information is missing and ask one
short clarifying question. Do not combine different measures such as stock,
production, supply, dispatch, purchase, scrap and quality. Never guess. The workbook
is a snapshot, not live data. End with one source worksheet name only if it supports
what you said."""
    response = ollama.chat(model=model_name, messages=[
        {"role": "system", "content": system},
        {"role": "user", "content": f"Question: {question}\n\nWorkbook evidence:\n{context}"}
    ], options={"temperature": 0})
    answer = response["message"]["content"].strip()
    sources = sorted(set(h["sheet"] for h in hits))
    return answer, sources, hits


def answer_question(question, frames, documents, vectors, model_name):
    direct = structured_answer(question, frames)
    if direct is not None:
        return direct
    return answer_with_ai(question, documents, vectors, model_name)


with st.sidebar:
    st.header("Local AI setup")
    model_name = st.text_input("Ollama model name", value="llama3.2:3b")
    st.caption("Ollama must be running on this Mac, with this model downloaded.")
    st.divider()
    st.caption("Workbook data and AI inference are processed locally on this Mac.")

uploaded = st.file_uploader("Upload the factory Excel workbook (.xlsx)", type=["xlsx"])
if uploaded:
    file_bytes = uploaded.getvalue()
    file_hash = hashlib.sha256(file_bytes).hexdigest()
    with st.spinner("Reading workbook worksheets..."):
        frames, report = read_workbook(file_bytes)
        documents = build_documents(frames)
    st.success(f"Loaded {len(frames)} worksheets and prepared {len(documents):,} searchable records.")
    with st.expander("Workbook loading report"):
        st.dataframe(pd.DataFrame(report, columns=["Worksheet", "Rows", "Status"]), use_container_width=True)
    if not documents:
        st.error("No searchable rows were found in this workbook.")
        st.stop()
    with st.spinner("Preparing search index (cached for this workbook)..."):
        texts = [d["text"] for d in documents]
        vectors = build_vectors(file_hash, texts)
    if "messages" not in st.session_state:
        st.session_state.messages = []
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
    question = st.chat_input("Ask a question about the factory workbook...")
    if question:
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"):
            try:
                with st.spinner("Checking the workbook..."):
                    answer, sources, hits = answer_question(question, frames, documents, vectors, model_name)
                st.markdown(answer)
                if sources:
                    with st.expander("View source", expanded=False):
                        st.caption("Worksheet(s): " + ", ".join(sources))
                        for hit in hits:
                            st.markdown(f"**{hit['sheet']} — row {hit['row']}**")
                            st.text(hit["text"])
                st.session_state.messages.append({"role": "assistant", "content": answer})
            except Exception as error:
                st.error(f"The chatbot could not complete the request: {error}")
else:
    st.info("Upload the steel factory Excel workbook to start chatting.")
    st.markdown("**Try asking:**\n- What is the actual supply quantity of STAND STOPPER BRKT?\n- What is the production quantity of part 3106231?\n- What is the BOP stock quantity of Seat Hook?\n- What is the rejection quantity of N-217 BRKT ENGG. LAMP?\n- What is the total production quantity?")
