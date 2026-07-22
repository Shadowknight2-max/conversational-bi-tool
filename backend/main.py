from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import pandas as pd
import numpy as np
import json
import requests
import os
from io import StringIO, BytesIO
from typing import List, Dict, Any, Optional
from pydantic import BaseModel
import re
from openai import OpenAI

# ---------------------------------------------------------------------------
# AI provider configuration
# If GROQ_API_KEY is set, use Groq cloud (fast, free). Otherwise fall back
# to local Ollama.
# ---------------------------------------------------------------------------
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_MODEL   = os.getenv("GROQ_MODEL", "llama3-8b-8192")
OLLAMA_URL   = os.getenv("OLLAMA_URL", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5-coder:1.5b")

def _ai_json(prompt: str, json_schema: dict) -> dict:
    """
    Call either Groq (cloud) or Ollama (local) and return a parsed JSON dict.
    Groq uses the OpenAI-compatible chat completions API with JSON mode.
    Ollama uses its /api/generate endpoint with structured output.
    """
    if GROQ_API_KEY:
        client = OpenAI(api_key=GROQ_API_KEY, base_url="https://api.groq.com/openai/v1")
        resp = client.chat.completions.create(
            model=GROQ_MODEL,
            messages=[
                {"role": "system", "content": "You are a BI assistant. Always respond with valid JSON only."},
                {"role": "user",   "content": prompt}
            ],
            response_format={"type": "json_object"},
            temperature=0.0,
            max_tokens=400,
        )
        return json.loads(resp.choices[0].message.content)
    else:
        # Ollama fallback
        r = requests.post(
            f"{OLLAMA_URL}/api/generate",
            json={
                "model": OLLAMA_MODEL,
                "prompt": prompt,
                "stream": False,
                "options": {"num_predict": 350, "temperature": 0.0},
                "format": json_schema,
            },
            timeout=120,
        )
        return json.loads(r.json()["response"])

app = FastAPI(title="Conversational BI Tool API")

_ALLOW_ORIGINS = [
    "http://localhost:5173",
    "http://localhost:3000",
    os.getenv("FRONTEND_URL", ""),   # set this on Railway to your Vercel URL
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=[o for o in _ALLOW_ORIGINS if o],
    allow_origin_regex=r"https://.*\.vercel\.app",
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

datasets = {}

class ColumnInfo(BaseModel):
    name: str
    dtype: str
    unique_count: int
    sample_values: List[Any]

class ChartConfig(BaseModel):
    chart_type: str
    title: str
    x_axis: Optional[str] = None
    y_axis: Optional[str] = None
    category: Optional[str] = None
    value: Optional[str] = None
    color: Optional[str] = "#8884d8"
    description: Optional[str] = None

class DashboardConfig(BaseModel):
    charts: List[ChartConfig]

class ChatRequest(BaseModel):
    dataset_id: str
    message: str
    conversation_history: Optional[List[Dict[str, str]]] = []

class ChatResponse(BaseModel):
    response_text: str
    chart_config: Optional[ChartConfig] = None
    data: Optional[List[Dict]] = None


# --- helpers ----------------------------------------------------------------

def _is_date_col(series: pd.Series) -> bool:
    """Return True if series looks like dates."""
    if pd.api.types.is_datetime64_any_dtype(series):
        return True
    sample = series.dropna().head(20).astype(str)
    parsed = pd.to_datetime(sample, errors='coerce', infer_datetime_format=True)
    return parsed.notna().mean() > 0.8


def _safe_numeric(series: pd.Series) -> bool:
    return pd.api.types.is_numeric_dtype(series)


def clean_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Smart missing-value imputation: median/mean for numeric, mode for categorical."""
    df_clean = df.copy()

    # Try to parse datetime columns that pandas read as int (nanosecond timestamps)
    for col in df_clean.columns:
        if pd.api.types.is_integer_dtype(df_clean[col]):
            # nanosecond epoch heuristic: values > 1e15 are likely datetime64 in ns
            if df_clean[col].dropna().abs().median() > 1e15:
                try:
                    df_clean[col] = pd.to_datetime(df_clean[col], unit='ns')
                    print(f"Column '{col}': converted int nanoseconds -> datetime")
                except Exception:
                    pass

    for col in df_clean.columns:
        missing_count = int(df_clean[col].isnull().sum())
        if missing_count == 0:
            continue

        if _safe_numeric(df_clean[col]):
            skewness = df_clean[col].skew()
            if abs(skewness) > 1:
                fill_value = df_clean[col].median()
                print(f"Column '{col}': skewed -> MEDIAN imputation")
            else:
                fill_value = df_clean[col].mean()
                print(f"Column '{col}': normal -> MEAN imputation")
            df_clean[col] = df_clean[col].fillna(fill_value)
        elif pd.api.types.is_datetime64_any_dtype(df_clean[col]):
            fill_value = df_clean[col].mode()[0] if df_clean[col].mode().size else pd.NaT
            df_clean[col] = df_clean[col].fillna(fill_value)
        else:
            mode_val = df_clean[col].mode()
            if len(mode_val) > 0:
                df_clean[col] = df_clean[col].fillna(mode_val[0])
                print(f"Column '{col}': categorical - MODE imputation")

    # Normalize low-cardinality string columns (strip whitespace, fix case)
    for col in df_clean.columns:
        if df_clean[col].dtype == object:
            n_unique_raw = df_clean[col].nunique()
            stripped = df_clean[col].str.strip().str.title()
            n_unique_norm = stripped.nunique()
            # Only normalize if it reduces unique values (catches 'basic ' vs 'Basic')
            if n_unique_norm <= n_unique_raw and n_unique_norm <= 50:
                df_clean[col] = stripped

    return df_clean


def get_column_metadata(df: pd.DataFrame) -> List[ColumnInfo]:
    metadata = []
    for col in df.columns:
        dtype = str(df[col].dtype)
        unique_count = int(df[col].nunique())
        sample = df[col].dropna().head(5).tolist()
        # Convert timestamps to strings for JSON serialisation
        sample = [str(v) if isinstance(v, (pd.Timestamp,)) else v for v in sample]
        metadata.append(ColumnInfo(name=col, dtype=dtype, unique_count=unique_count, sample_values=sample))
    return metadata


def generate_fallback_charts(metadata: List[ColumnInfo], df: pd.DataFrame) -> DashboardConfig:
    """Heuristic chart generation - used when Ollama is unavailable."""
    charts = []
    cols = {m.name: m for m in metadata}

    numeric_cols = [m for m in metadata if _safe_numeric(df[m.name])]
    # Categorical: low cardinality object/string cols, exclude ID-like columns
    categorical_cols = [
        m for m in metadata
        if df[m.name].dtype == object
        and 2 <= m.unique_count <= 20
        and not any(kw in m.name.lower() for kw in ['id', 'email', 'phone', 'name', 'address'])
    ]
    date_cols = [m for m in metadata if pd.api.types.is_datetime64_any_dtype(df[m.name])]

    # 1. Pie chart: best low-cardinality categorical col
    if categorical_cols:
        pie_col = categorical_cols[0]
        charts.append(ChartConfig(
            chart_type="pie",
            title=f"Distribution by {pie_col.name}",
            category=pie_col.name,
            value="__count__",  # special token - handled in /api/data
            color="#8884d8",
            description=f"Breakdown of records by {pie_col.name}"
        ))

    # 2. Bar chart: categorical x vs numeric y
    if categorical_cols and numeric_cols:
        bar_x = categorical_cols[0]
        bar_y = numeric_cols[0]
        charts.append(ChartConfig(
            chart_type="bar",
            title=f"Average {bar_y.name} by {bar_x.name}",
            x_axis=bar_x.name,
            y_axis=bar_y.name,
            color="#82ca9d",
            description=f"Comparison of {bar_y.name} across {bar_x.name} groups"
        ))

    # 3. Line chart: date x vs numeric y
    if date_cols and numeric_cols:
        line_x = date_cols[0]
        line_y = numeric_cols[0]
        charts.append(ChartConfig(
            chart_type="line",
            title=f"{line_y.name} Over Time",
            x_axis=line_x.name,
            y_axis=line_y.name,
            color="#ffc658",
            description=f"Trend of {line_y.name} over time"
        ))
    elif len(numeric_cols) >= 1 and categorical_cols:
        # Fallback line: use categorical x (aggregated)
        line_x = categorical_cols[0]
        line_y = numeric_cols[0]
        charts.append(ChartConfig(
            chart_type="line",
            title=f"{line_y.name} by {line_x.name}",
            x_axis=line_x.name,
            y_axis=line_y.name,
            color="#ffc658",
        ))

    # 4. Scatter: two numeric cols
    if len(numeric_cols) >= 2:
        charts.append(ChartConfig(
            chart_type="scatter",
            title=f"{numeric_cols[0].name} vs {numeric_cols[1].name}",
            x_axis=numeric_cols[0].name,
            y_axis=numeric_cols[1].name,
            color="#ff7300",
            description=f"Relationship between {numeric_cols[0].name} and {numeric_cols[1].name}"
        ))

    if not charts:
        # Last resort: just show first two columns as bar
        if len(metadata) >= 2:
            charts.append(ChartConfig(
                chart_type="bar",
                title=f"{metadata[0].name} overview",
                x_axis=metadata[0].name,
                y_axis=metadata[1].name if _safe_numeric(df[metadata[1].name]) else metadata[0].name,
                color="#8884d8",
            ))

    return DashboardConfig(charts=charts)


def query_ollama_for_charts(metadata: List[ColumnInfo], row_count: int, df: pd.DataFrame) -> DashboardConfig:
    columns_desc = "\n".join([
        f"- {m.name} ({m.dtype}): {m.unique_count} unique values, samples: {m.sample_values[:3]}"
        for m in metadata
    ])

    prompt = f"""You are a Business Intelligence expert. Given the following dataset metadata, generate the best dashboard configuration.

Dataset Info:
- Total Rows: {row_count}
- Columns:
{columns_desc}

Rules:
1. Generate 2-4 charts that reveal the most important insights
2. For bar/line/area/scatter: specify x_axis and y_axis using EXACT column names from the list above
3. For pie charts: specify category (low-cardinality string column) and value (numeric column)
4. Choose appropriate chart types based on data types
5. Prefer time-series line charts for datetime columns
6. Prefer bar charts for categorical comparisons
7. Prefer pie charts for proportional data (low unique count categories, max 15)
8. Do NOT use ID columns, email, phone, or name columns as axes

Return ONLY a valid JSON object:
{{
  "charts": [
    {{
      "chart_type": "bar|line|pie|area|scatter",
      "title": "string",
      "x_axis": "column_name or null",
      "y_axis": "column_name or null",
      "category": "column_name or null (for pie)",
      "value": "column_name or null (for pie)",
      "color": "#hexcolor",
      "description": "Brief insight description"
    }}
  ]
}}"""

    try:
        dashboard_schema = {
            "type": "object",
            "properties": {
                "charts": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "chart_type": {"type": "string", "enum": ["bar", "line", "pie", "area", "scatter"]},
                            "title":      {"type": "string"},
                            "x_axis":     {"type": "string"},
                            "y_axis":     {"type": "string"},
                            "category":   {"type": "string"},
                            "value":      {"type": "string"},
                            "color":      {"type": "string"},
                            "description":{"type": "string"}
                        },
                        "required": ["chart_type", "title"]
                    }
                }
            },
            "required": ["charts"]
        }
        ai_response = _ai_json(prompt, dashboard_schema)
        # Validate that AI-referenced columns exist
        all_col_names = {m.name for m in metadata}
        valid_charts = []
        for c in ai_response.get("charts", []):
            for field in ["x_axis", "y_axis", "category", "value"]:
                if c.get(field) and c[field] not in all_col_names:
                    c[field] = None
            valid_charts.append(ChartConfig(**c))
        if valid_charts:
            return DashboardConfig(charts=valid_charts)
        raise ValueError("No valid charts from AI")
    except Exception as e:
        print(f"Ollama error: {e}")
        return generate_fallback_charts(metadata, df)


# --- Routes -----------------------------------------------------------------

@app.post("/api/upload")
async def upload_file(file: UploadFile = File(...)):
    if not file.filename.endswith(('.csv', '.xlsx', '.xls')):
        raise HTTPException(400, "Only CSV and Excel files are supported")
    try:
        contents = await file.read()
        if file.filename.endswith('.csv'):
            df = pd.read_csv(StringIO(contents.decode('utf-8', errors='replace')))
        else:
            df = pd.read_excel(BytesIO(contents))

        df_clean = clean_dataframe(df)
        dataset_id = f"dataset_{len(datasets)}"
        datasets[dataset_id] = df_clean

        metadata = get_column_metadata(df_clean)
        missing = {col: int(df[col].isnull().sum()) for col in df.columns}

        # Serialise preview safely
        preview_df = df_clean.head(10).copy()
        for col in preview_df.columns:
            if pd.api.types.is_datetime64_any_dtype(preview_df[col]):
                preview_df[col] = preview_df[col].dt.strftime('%Y-%m-%d')

        return {
            "dataset_id": dataset_id,
            "metadata": [m.dict() for m in metadata],
            "row_count": len(df_clean),
            "missing_values": missing,
            "preview": preview_df.to_dict(orient='records')
        }
    except Exception as e:
        raise HTTPException(500, f"Error processing file: {str(e)}")


@app.post("/api/generate-dashboard")
async def generate_dashboard(request: Dict[str, Any]):
    dataset_id = request.get("dataset_id")
    if dataset_id not in datasets:
        raise HTTPException(404, "Dataset not found. Please upload first.")
    df = datasets[dataset_id]
    metadata = get_column_metadata(df)
    config = query_ollama_for_charts(metadata, len(df), df)
    return {"dataset_id": dataset_id, "charts": [c.dict() for c in config.charts]}


@app.get("/api/data/{dataset_id}")
async def get_dataset_data(
    dataset_id: str,
    chart_type: str = None,
    x_axis: str = None,
    y_axis: str = None,
    category: str = None,
    value: str = None
):
    if dataset_id not in datasets:
        raise HTTPException(404, "Dataset not found")

    df = datasets[dataset_id]

    def _serialise(df_out: pd.DataFrame) -> list:
        """Convert datetime columns to strings before JSON dump."""
        for col in df_out.columns:
            if pd.api.types.is_datetime64_any_dtype(df_out[col]):
                df_out[col] = df_out[col].dt.strftime('%Y-%m-%d')
        return df_out.replace({np.nan: None}).to_dict(orient='records')

    # -- Pie chart ----------------------------------------------------------
    if chart_type == "pie" and category:
        if category not in df.columns:
            raise HTTPException(400, f"Column '{category}' not found")

        if value == "__count__" or not value or value not in df.columns:
            # count occurrences
            data = df[category].value_counts().reset_index()
            data.columns = ["name", "value"]
        else:
            if not _safe_numeric(df[value]):
                raise HTTPException(400, f"Column '{value}' is not numeric")
            data = df.groupby(category)[value].sum().reset_index()
            data.columns = ["name", "value"]

        return _serialise(data)

    # -- Bar chart ----------------------------------------------------------
    elif chart_type == "bar" and x_axis and y_axis:
        if x_axis not in df.columns or y_axis not in df.columns:
            raise HTTPException(400, "Column not found")
        if not _safe_numeric(df[y_axis]):
            raise HTTPException(400, f"y_axis '{y_axis}' must be numeric for bar chart")
        data = df.groupby(x_axis)[y_axis].mean().reset_index()
        data = data.sort_values(y_axis, ascending=False).head(20)  # cap at 20 bars
        return _serialise(data)

    # -- Line / Area chart --------------------------------------------------
    elif chart_type in ["line", "area"] and x_axis and y_axis:
        if x_axis not in df.columns or y_axis not in df.columns:
            raise HTTPException(400, "Column not found")
        if not _safe_numeric(df[y_axis]):
            raise HTTPException(400, f"y_axis '{y_axis}' must be numeric")

        if pd.api.types.is_datetime64_any_dtype(df[x_axis]):
            # Group by month for time-series
            tmp = df[[x_axis, y_axis]].copy()
            tmp["__period__"] = tmp[x_axis].dt.to_period("M").dt.to_timestamp()
            data = tmp.groupby("__period__")[y_axis].mean().reset_index()
            data.columns = [x_axis, y_axis]
            data = data.sort_values(x_axis)
        elif df[x_axis].dtype == object and df[x_axis].nunique() <= 50:
            # Low-cardinality categorical x - aggregate
            data = df.groupby(x_axis)[y_axis].mean().reset_index()
        else:
            # Numeric x: sample up to 200 points, sorted
            data = df[[x_axis, y_axis]].dropna().sort_values(x_axis).head(200)

        return _serialise(data)

    # -- Scatter chart ------------------------------------------------------
    elif chart_type == "scatter" and x_axis and y_axis:
        if x_axis not in df.columns or y_axis not in df.columns:
            raise HTTPException(400, "Column not found")
        if not _safe_numeric(df[x_axis]) or not _safe_numeric(df[y_axis]):
            raise HTTPException(400, "Both axes must be numeric for scatter chart")
        data = df[[x_axis, y_axis]].dropna().head(500)  # cap at 500 points
        return _serialise(data)

    # -- Default: return preview rows ---------------------------------------
    data = df.head(100).copy()
    return _serialise(data)


@app.get("/api/health")
async def health_check():
    return {"status": "ok", "datasets_loaded": len(datasets)}

@app.post("/api/chat", response_model=ChatResponse)
async def chat_with_data(request: ChatRequest):
    """
    Conversational interface: user asks a question, AI suggests a chart.
    100% local - uses Ollama with structured output.
    """
    if request.dataset_id not in datasets:
        raise HTTPException(404, "Dataset not found. Please upload first.")
    
    df = datasets[request.dataset_id]
    metadata = get_column_metadata(df)
    
    # Build rich context for the AI
    columns_desc = "\n".join([
        f"- {m.name} ({m.dtype}): {m.unique_count} unique values"
        for m in metadata
    ])
    
    # Detect if user is asking for a chart or just chatting
    chart_keywords = ["show", "chart", "graph", "plot", "compare", "distribution", 
                      "average", "sum", "trend", "by", "over", "vs", "versus",
                      "pie", "bar", "line", "scatter", "area"]
    is_chart_request = any(kw in request.message.lower() for kw in chart_keywords)
    
    if not is_chart_request:
        # General chat - no chart needed
        return ChatResponse(
            response_text="I can help you create charts from your data. Try asking something like 'Show me average age by segment' or 'Plot sales over time'.",
            chart_config=None,
            data=None
        )
    
    # Build the AI prompt for chart generation from natural language
    prompt = f"""You are a Business Intelligence assistant. The user asked: "{request.message}"

Available dataset columns:
{columns_desc}

Your task: Determine if this request can be fulfilled with a chart. If yes, generate the chart configuration.
If the request is unclear, create the best possible chart based on the intent.

Rules:
1. Use ONLY column names that exist in the dataset above
2. For "average", "mean", "avg" -> the backend will use mean aggregation
3. For "total", "sum" -> the backend will use sum aggregation  
4. For "count", "distribution" -> use count aggregation
5. Pick the most appropriate chart type:
   - "pie" or "distribution" -> pie chart (category + count)
   - "trend", "time", "over" -> line chart (date on x-axis)
   - "compare", "by" -> bar chart (category vs numeric)
   - "relationship", "vs", "correlation" -> scatter (2 numeric)
   - "area", "cumulative" -> area chart

Return JSON matching this schema:
{{
  "fulfillable": true/false,
  "reasoning": "Brief explanation of what you'll show",
  "chart": {{
    "chart_type": "bar|line|pie|area|scatter",
    "title": "Descriptive title",
    "x_axis": "column_name or null",
    "y_axis": "column_name or null", 
    "category": "column_name or null (for pie)",
    "value": "column_name or null (for pie)",
    "aggregation": "sum|mean|count|none",
    "color": "#hexcolor",
    "description": "What this chart shows"
  }}
}}"""

    try:
        chat_schema = {
            "type": "object",
            "properties": {
                "fulfillable": {"type": "boolean"},
                "reasoning":   {"type": "string"},
                "chart": {
                    "type": "object",
                    "properties": {
                        "chart_type":   {"type": "string", "enum": ["bar", "line", "pie", "area", "scatter"]},
                        "title":        {"type": "string"},
                        "x_axis":       {"type": "string"},
                        "y_axis":       {"type": "string"},
                        "category":     {"type": "string"},
                        "value":        {"type": "string"},
                        "aggregation":  {"type": "string", "enum": ["sum", "mean", "count", "none"]},
                        "color":        {"type": "string"},
                        "description":  {"type": "string"}
                    },
                    "required": ["chart_type", "title"]
                }
            },
            "required": ["fulfillable", "chart"]
        }
        ai_response = _ai_json(prompt, chat_schema)
        
        if not ai_response.get("fulfillable", False):
            return ChatResponse(
                response_text=f"I understand you want to {request.message}, but I couldn't determine the right columns. Available columns: {', '.join([m.name for m in metadata])}. Try being more specific, e.g., 'Show me [column_name] by [column_name]'",
                chart_config=None,
                data=None
            )
        
        chart_data = ai_response["chart"]
        
        # Validate columns exist
        all_cols = [m.name for m in metadata]
        for field in ["x_axis", "y_axis", "category", "value"]:
            if chart_data.get(field) and chart_data[field] not in all_cols:
                return ChatResponse(
                    response_text=f"I suggested using '{chart_data[field]}' but that column doesn't exist. Available: {', '.join(all_cols)}",
                    chart_config=None,
                    data=None
                )
        
        # Build chart config
        config = ChartConfig(
            chart_type=chart_data["chart_type"],
            title=chart_data["title"],
            x_axis=chart_data.get("x_axis"),
            y_axis=chart_data.get("y_axis"),
            category=chart_data.get("category"),
            value=chart_data.get("value"),
            color=chart_data.get("color", "#8884d8"),
            description=chart_data.get("description", ai_response.get("reasoning", ""))
        )
        
        # Fetch data for this chart with aggregation support
        chart_data_result = fetch_chart_data_with_agg(
            df, config, chart_data.get("aggregation", "none")
        )
        
        return ChatResponse(
            response_text=ai_response.get("reasoning", "Here is the chart matching your request."),
            chart_config=config,
            data=chart_data_result
        )
        
    except Exception as e:
        print(f"Chat error: {e}")
        return ChatResponse(
            response_text="I'm having trouble connecting to the AI model. Make sure Ollama is running with 'ollama serve'.",
            chart_config=None,
            data=None
        )

def fetch_chart_data_with_agg(df: pd.DataFrame, config: ChartConfig, aggregation: str) -> List[Dict]:
    """
    Enhanced data fetching with aggregation support for conversational queries.
    """
    try:
        def _serialise(df_out: pd.DataFrame) -> list:
            for col in df_out.columns:
                if pd.api.types.is_datetime64_any_dtype(df_out[col]):
                    df_out[col] = df_out[col].dt.strftime('%Y-%m-%d')
            return df_out.replace({np.nan: None}).to_dict(orient='records')

        if config.chart_type == "pie" and config.category and config.value:
            if aggregation == "count":
                data = df[config.category].value_counts().reset_index()
                data.columns = ["name", "value"]
            else:
                data = df.groupby(config.category)[config.value].sum().reset_index()
                data = data.rename(columns={config.category: "name", config.value: "value"})
            return _serialise(data)
        
        elif config.chart_type in ["bar", "line", "area", "scatter"]:
            if not config.x_axis or not config.y_axis:
                return []
            
            # Determine aggregation
            agg_func = "sum"
            if aggregation == "mean":
                agg_func = "mean"
            elif aggregation == "count":
                agg_func = "count"
            
            if config.chart_type == "bar":
                # Group by x_axis and aggregate y_axis
                if pd.api.types.is_numeric_dtype(df[config.y_axis]):
                    if agg_func == "mean":
                        data = df.groupby(config.x_axis)[config.y_axis].mean().reset_index()
                    elif agg_func == "count":
                        data = df.groupby(config.x_axis).size().reset_index(name=config.y_axis)
                    else:
                        data = df.groupby(config.x_axis)[config.y_axis].sum().reset_index()
                else:
                    data = df.groupby(config.x_axis).size().reset_index(name="count")
                    config.y_axis = "count"
                
                data = data.sort_values(config.y_axis, ascending=False).head(20)
                return _serialise(data)
            
            elif config.chart_type in ["line", "area"]:
                # Check if x_axis is datetime
                if pd.api.types.is_datetime64_any_dtype(df[config.x_axis]):
                    # Monthly aggregation
                    df_copy = df.copy()
                    df_copy['_month'] = df_copy[config.x_axis].dt.to_period('M').dt.to_timestamp()
                    if agg_func == "mean":
                        data = df_copy.groupby('_month')[config.y_axis].mean().reset_index()
                    else:
                        data = df_copy.groupby('_month')[config.y_axis].sum().reset_index()
                    data = data.rename(columns={'_month': config.x_axis})
                    data = data.sort_values(config.x_axis)
                    return _serialise(data)
                else:
                    if agg_func == "mean":
                        data = df.groupby(config.x_axis)[config.y_axis].mean().reset_index()
                    else:
                        data = df.groupby(config.x_axis)[config.y_axis].sum().reset_index()
                    data = data.sort_values(config.x_axis).head(50)
                    return _serialise(data)
            
            elif config.chart_type == "scatter":
                data = df[[config.x_axis, config.y_axis]].dropna().head(500)
                return _serialise(data)
        
        return []
    except Exception as e:
        print(f"Data fetch error: {e}")
        return []


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
