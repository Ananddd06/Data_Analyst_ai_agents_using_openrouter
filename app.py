import io
import json
import os
import re
from datetime import datetime

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import streamlit as st
from dotenv import load_dotenv
from openai import OpenAI

plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

load_dotenv()

OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")
if not OPENROUTER_API_KEY:
    raise RuntimeError("Please set OPENROUTER_API_KEY env variable.")

OPENROUTER_BASE_URL = os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")

client = OpenAI(
    api_key=OPENROUTER_API_KEY,
    base_url=OPENROUTER_BASE_URL,
)


# ─────────────────────────────────────────────
# PLANNER AGENT
# ─────────────────────────────────────────────

def call_planner_llm(schema_text: str, question: str) -> tuple[dict, str]:
    system_prompt = """
    You are a data analysis planner. Convert user questions into JSON plans.
    JSON Structure (REQUIRED):
    {
      "operation": "group_by_summary",
      "group_by": ["column_name"],
      "filters": [],
      "target_column": "column_to_analyze",
      "metric": "sum",
      "need_chart": true,
      "chart_type": "bar"
    }
    Fields:
    - operation: Always use "group_by_summary" (most flexible)
    - group_by: Columns to group by (e.g., ["Product Name"] or ["Category", "Region"])
    - filters: Optional filters, e.g., [{"column": "Year", "op": "==", "value": "2023"}]
    - target_column: Column to aggregate (must exist in schema!)
    - metric: One of: sum, mean, count, max, min
    - need_chart: true (always show chart)
    - chart_type: bar, line, or pie
    Quick Rules:
    - Use ONLY columns from the provided schema
    - For "this year", look for year columns or use the latest year in data
    - For "top N", use appropriate group_by and metric
    - For comparisons, use filters to split groups
    Think briefly, then output the complete JSON.
    """.strip()

    messages = [
        {"role": "system", "content": system_prompt},
        {
            "role": "user",
            "content": (
                f"Dataset:\n{schema_text}\n\nQuestion:\n{question}\n\n"
                "Reminder: After analyzing, output the complete JSON plan."
            ),
        },
    ]

    resp = client.chat.completions.create(
        model="z-ai/glm-4.5-air:free",
        messages=messages,
        max_tokens=8192,
    )

    message = resp.choices[0].message
    content = (message.content or "").strip()
    reasoning_content = getattr(message, "reasoning_content", None) or ""
    finish_reason = resp.choices[0].finish_reason

    def extract_json_from_text(text: str) -> dict | None:
        if not text:
            return None
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            pass

        code_block_match = re.search(r'```(?:json)?\s*(\{[\s\S]*?\})\s*```', text, re.DOTALL)
        if code_block_match:
            try:
                return json.loads(code_block_match.group(1))
            except json.JSONDecodeError:
                pass

        def find_all_json_objects(s):
            objects = []
            depth = 0
            start_idx = None
            in_string = False
            escape_next = False
            for i, char in enumerate(s):
                if escape_next:
                    escape_next = False
                    continue
                if char == '\\':
                    escape_next = True
                    continue
                if char == '"' and not in_string:
                    in_string = True
                elif char == '"' and in_string:
                    in_string = False
                elif not in_string:
                    if char == '{':
                        if depth == 0:
                            start_idx = i
                        depth += 1
                    elif char == '}':
                        depth -= 1
                        if depth == 0 and start_idx is not None:
                            objects.append(s[start_idx:i + 1])
                            start_idx = None
            return objects

        for candidate in find_all_json_objects(text):
            try:
                parsed = json.loads(candidate)
                if isinstance(parsed, dict) and any(
                    k in parsed for k in ['operation', 'target_column', 'metric', 'group_by']
                ):
                    return parsed
            except json.JSONDecodeError:
                continue

        for i in range(len(text)):
            if text[i] == '{':
                decoder = json.JSONDecoder()
                try:
                    parsed, _ = decoder.raw_decode(text[i:])
                    if isinstance(parsed, dict) and any(
                        k in parsed for k in ['operation', 'target_column', 'metric', 'group_by']
                    ):
                        return parsed
                except json.JSONDecodeError:
                    continue

        return None

    if reasoning_content:
        plan = extract_json_from_text(reasoning_content)
        if plan is not None:
            return plan, reasoning_content

    plan = extract_json_from_text(content)
    if plan is not None:
        return plan, reasoning_content

    error_msg = (
        f"Planner returned non-JSON content.\n"
        f"Finish reason: {finish_reason}\n"
        f"Content received: {repr(content[:500]) if content else '(empty)'}\n"
        f"Reasoning content length: {len(reasoning_content) if reasoning_content else 0}\n"
        f"Reasoning content sample: {reasoning_content[:500] if reasoning_content else '(none)'}"
    )
    if finish_reason == "length":
        error_msg += "\n\nNote: Response was truncated due to token limit."
    raise ValueError(error_msg)


# ─────────────────────────────────────────────
# EXPLAINER AGENT
# ─────────────────────────────────────────────

def call_explainer_llm(question: str, plan: dict, result_summary: list) -> tuple[str, str]:
    system_prompt = """
    You are a senior data analyst explaining insights to business stakeholders.
    The user asked a question about their CSV data.
    Another agent already designed an analysis plan and we executed it in Python.
    You will now explain the results in clear, engaging, non-technical language.
    Requirements:
    - Start with a direct 1-2 sentence answer to their question
    - Use bullet points (3-5 points) to highlight key insights, trends, or comparisons
    - Include specific numbers and percentages where relevant
    - Use business-friendly language (avoid technical jargon like "aggregation", "groupby")
    - If the data shows interesting patterns, point them out
    - End with a brief recommendation or next step if appropriate
    Keep it concise and actionable.
    """.strip()

    limited_summary = result_summary[:20] if len(result_summary) > 20 else result_summary

    user_content = f"""
    User question:
    {question}
    Analysis performed:
    {json.dumps(plan, indent=2)}
    Results (top rows):
    {json.dumps(limited_summary, indent=2)}
    Total rows in result: {len(result_summary)}
    """.strip()

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_content},
    ]

    resp = client.chat.completions.create(
        model="z-ai/glm-4.5-air:free",
        messages=messages,
        max_tokens=2048,
    )

    message = resp.choices[0].message
    content = (message.content or "").strip()
    reasoning_content = getattr(message, "reasoning_content", None) or ""

    if not content and reasoning_content:
        content = reasoning_content.strip()

    return (
        content if content else "Unable to generate explanation from the model response.",
        reasoning_content,
    )


# ─────────────────────────────────────────────
# HELPER FUNCTIONS
# ─────────────────────────────────────────────

def get_schema_description(df: pd.DataFrame, max_rows: int = 3) -> str:
    schema_lines = ["Columns:"]
    for col, dtype in df.dtypes.items():
        if dtype == 'object' and df[col].nunique() < 20:
            unique_vals = df[col].dropna().unique()[:5]
            schema_lines.append(
                f"- {col} ({dtype}) - sample values: {', '.join(map(str, unique_vals))}"
            )
        else:
            schema_lines.append(f"- {col} ({dtype})")
    sample = df.head(max_rows).to_markdown(index=False)
    return "\n".join(schema_lines) + "\n\nSample rows:\n" + sample


def preprocess_dates(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    date_columns = []
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            date_columns.append(col)
            continue
        if any(x in col.lower() for x in ['date', 'time', 'day']):
            try:
                df[col] = pd.to_datetime(df[col], errors='coerce')
                if df[col].notna().sum() > 0:
                    date_columns.append(col)
            except Exception:
                pass
    for col in date_columns:
        if col in df.columns and pd.api.types.is_datetime64_any_dtype(df[col]):
            df[f'{col}_year'] = df[col].dt.year
            df[f'{col}_month'] = df[col].dt.month
            df[f'{col}_year_month'] = df[col].dt.to_period('M').astype(str)
    return df


def apply_filters(df: pd.DataFrame, filters: list) -> pd.DataFrame:
    if not filters:
        return df
    filtered = df.copy()
    for f in filters:
        col = f.get("column")
        op = f.get("op")
        val = f.get("value")
        if col not in filtered.columns:
            continue
        try:
            val_cast = pd.to_numeric(val)
        except Exception:
            val_cast = val
        if op == "==":
            filtered = filtered[filtered[col] == val_cast]
        elif op == "!=":
            filtered = filtered[filtered[col] != val_cast]
        elif op == ">":
            filtered = filtered[filtered[col] > val_cast]
        elif op == "<":
            filtered = filtered[filtered[col] < val_cast]
        elif op == ">=":
            filtered = filtered[filtered[col] >= val_cast]
        elif op == "<=":
            filtered = filtered[filtered[col] <= val_cast]
        elif op == "contains":
            filtered = filtered[
                filtered[col].astype(str).str.contains(str(val_cast), case=False, na=False)
            ]
    return filtered


def run_analysis_plan(df: pd.DataFrame, plan: dict) -> pd.DataFrame:
    op = plan.get("operation")
    target_col = plan.get("target_column")
    group_by = plan.get("group_by") or []
    filters = plan.get("filters") or []
    metric = plan.get("metric", "sum")

    if filters:
        df = apply_filters(df, filters)

    if not op or not target_col or target_col not in df.columns:
        return df.head(20)

    if op in ("aggregate_compare", "group_by_summary", "filter_then_aggregate"):
        if not group_by:
            ops = {"sum": df[target_col].sum, "mean": df[target_col].mean,
                   "count": df[target_col].count, "max": df[target_col].max,
                   "min": df[target_col].min}
            if metric not in ops:
                raise ValueError(f"Unsupported metric: {metric}")
            value = ops[metric]()
            return pd.DataFrame({f"{metric}_{target_col}": [value]})

        ops = {"sum": "sum", "mean": "mean", "count": "count", "max": "max", "min": "min"}
        if metric not in ops:
            raise ValueError(f"Unsupported metric: {metric}")
        agg_df = df.groupby(group_by)[target_col].agg(metric).reset_index()
        agg_df = agg_df.sort_values(by=target_col, ascending=False)
        return agg_df

    return df.head(20)


def generate_chart(df: pd.DataFrame, plan: dict):
    if not plan.get("need_chart") or df.empty:
        return None

    chart_type = plan.get("chart_type", "bar")
    group_by = plan.get("group_by") or []
    target_col = plan.get("target_column")

    if not target_col or target_col not in df.columns:
        return None

    fig, ax = plt.subplots(figsize=(10, 6))

    if group_by:
        x_col = group_by[0]
        if x_col not in df.columns:
            return None
        plot_df = df.head(15)

        if chart_type == "bar":
            bars = ax.bar(
                range(len(plot_df)),
                plot_df[target_col],
                color=sns.color_palette("husl", len(plot_df)),
            )
            ax.set_xticks(range(len(plot_df)))
            ax.set_xticklabels(plot_df[x_col], rotation=45, ha='right')
            ax.set_ylabel(target_col, fontsize=12)
            ax.set_xlabel(x_col, fontsize=12)
            for bar, val in zip(bars, plot_df[target_col]):
                height = bar.get_height()
                ax.text(
                    bar.get_x() + bar.get_width() / 2., height,
                    f'{val:,.0f}' if abs(val) > 100 else f'{val:.2f}',
                    ha='center', va='bottom', fontsize=9,
                )
        elif chart_type == "line":
            ax.plot(range(len(plot_df)), plot_df[target_col], marker='o', linewidth=2, markersize=8)
            ax.set_xticks(range(len(plot_df)))
            ax.set_xticklabels(plot_df[x_col], rotation=45, ha='right')
            ax.set_ylabel(target_col, fontsize=12)
            ax.set_xlabel(x_col, fontsize=12)
            ax.grid(True, alpha=0.3)
        elif chart_type == "pie" and len(plot_df) <= 10:
            ax.pie(plot_df[target_col], labels=plot_df[x_col], autopct='%1.1f%%', startangle=90)
            ax.axis('equal')
        else:
            bars = ax.bar(range(len(plot_df)), plot_df[target_col])
            ax.set_xticks(range(len(plot_df)))
            ax.set_xticklabels(plot_df[x_col], rotation=45, ha='right')

        title = f"{target_col} by {x_col}"
    else:
        ax.bar([target_col], [df[target_col].iloc[0]])
        title = f"{target_col}"

    ax.set_title(title, fontsize=14, fontweight='bold', pad=20)
    fig.tight_layout()

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches='tight')
    buf.seek(0)
    plt.close(fig)
    return buf


# ─────────────────────────────────────────────
# STREAMLIT UI
# ─────────────────────────────────────────────

st.set_page_config(
    page_title="AI Data Analyst Agent",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    .main-header { font-weight: 700; text-align: center; }
    .sub-header  { text-align: center; }
    .metric-card {
        border-radius: 0.5rem;
        border-left: 4px solid #1f77b4;
    }
    .insight-box {
        border-radius: 0.5rem;
        border-left: 4px solid #2ecc71;
        padding: 1rem;
    }
</style>
""", unsafe_allow_html=True)

st.markdown("<h1 class='main-header'>📊 AI Data Analyst Agent</h1>", unsafe_allow_html=True)
st.markdown(
    "<p class='sub-header'>Powered by DeepSeek V3.2 Speciale — upload any CSV and ask questions in plain English.</p>",
    unsafe_allow_html=True,
)

uploaded_file = st.file_uploader(
    "Upload CSV file", type=["csv"], help="Upload any CSV file to get started"
)

if uploaded_file is not None:
    try:
        df = pd.read_csv(uploaded_file)
        df = preprocess_dates(df)
    except Exception as e:
        st.error(f"Error loading CSV: {e}")
        st.stop()

    with st.expander("📋 Preview Data", expanded=False):
        col1, col2, col3 = st.columns(3)
        col1.metric("Total Rows", f"{len(df):,}")
        col2.metric("Total Columns", len(df.columns))
        col3.metric("Memory Usage", f"{df.memory_usage(deep=True).sum() / 1024 ** 2:.1f} MB")
        st.dataframe(df.head(100), use_container_width=True, height=300)
        st.markdown("**Numeric Columns Summary:**")
        numeric_cols = df.select_dtypes(include=['number']).columns
        if len(numeric_cols) > 0:
            st.dataframe(df[numeric_cols].describe(), use_container_width=True)

    st.markdown("---")

    col1, col2 = st.columns([4, 1])
    with col1:
        question = st.text_input(
            "Ask a question about your data",
            placeholder="e.g., Which product category had the highest sales last year?",
        )
    with col2:
        analyze_button = st.button("Analyze", type="primary", use_container_width=True)

    if analyze_button and question.strip():
        with st.spinner("🤔 Planner agent is designing the analysis..."):
            schema_text = get_schema_description(df)
            try:
                plan, planner_reasoning = call_planner_llm(schema_text, question)
            except Exception as e:
                st.error(f"Planner agent failed: {e}")
                st.stop()

        with st.expander("🗂️ Analysis Plan", expanded=False):
            col1, col2 = st.columns(2)
            with col1:
                st.json(plan)
            with col2:
                if planner_reasoning:
                    st.markdown("**AI Reasoning Process:**")
                    preview = (
                        planner_reasoning[:1000] + "..."
                        if len(planner_reasoning) > 1000
                        else planner_reasoning
                    )
                    st.text_area("Planner Reasoning", preview, height=200, label_visibility="collapsed")

        try:
            result_df = run_analysis_plan(df, plan)
        except Exception as e:
            st.error(f"Error running analysis: {e}")
            st.info("Tip: Try rephrasing your question or be more specific about the columns you want to analyze.")
            st.stop()

        st.markdown("---")
        st.markdown("## Results")

        chart_buf = generate_chart(result_df, plan)
        if chart_buf is not None:
            col1, col2 = st.columns([2, 1])
            with col1:
                st.image(chart_buf)
            with col2:
                st.markdown("### Key Metrics")
                target_col = plan.get("target_column")
                if target_col and target_col in result_df.columns:
                    st.metric("Total", f"{result_df[target_col].sum():,.2f}")
                    st.metric("Average", f"{result_df[target_col].mean():,.2f}")
                    st.metric("Max", f"{result_df[target_col].max():,.2f}")
                    st.metric("Min", f"{result_df[target_col].min():,.2f}")
        else:
            st.info("Chart generation skipped (not applicable for this query).")

        with st.expander("📊 Results Table", expanded=True):
            st.dataframe(result_df, use_container_width=True, height=400)
            csv_data = result_df.to_csv(index=False)
            st.download_button(
                label="⬇️ Download Results as CSV",
                data=csv_data,
                file_name=f"analysis_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                mime="text/csv",
            )

        with st.spinner("💬 Generating insights..."):
            result_df_serializable = result_df.copy()
            for col in result_df_serializable.columns:
                if pd.api.types.is_datetime64_any_dtype(result_df_serializable[col]):
                    result_df_serializable[col] = result_df_serializable[col].astype(str)
                elif hasattr(pd.api.types, 'is_period_dtype') and pd.api.types.is_period_dtype(result_df_serializable[col]):
                    result_df_serializable[col] = result_df_serializable[col].astype(str)

            result_summary = result_df_serializable.to_dict(orient="records")
            explanation, explainer_reasoning = call_explainer_llm(
                question=question,
                plan=plan,
                result_summary=result_summary,
            )

        st.markdown("---")
        st.markdown("## 💡 AI Insights")
        st.markdown(f'<div class="insight-box">{explanation}</div>', unsafe_allow_html=True)

        if explainer_reasoning:
            with st.expander("🧠 AI Reasoning Process", expanded=False):
                preview = (
                    explainer_reasoning[:1500] + "..."
                    if len(explainer_reasoning) > 1500
                    else explainer_reasoning
                )
                st.text_area("Explainer Reasoning", preview, height=300, label_visibility="collapsed")
