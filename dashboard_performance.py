import os
import glob
import pandas as pd
import streamlit as st
import plotly.express as px

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
REPORT_DIR = os.path.join(BASE_DIR, "reports", "model_evaluation")


def normalize(value):
    return str(value).lower().replace("_", "").replace(" ", "").replace("-", "")


def find_column(df, candidates):
    lookup = {normalize(col): col for col in df.columns}

    for candidate in candidates:
        key = normalize(candidate)
        if key in lookup:
            return lookup[key]

    return None


def load_report(filename):
    path = os.path.join(REPORT_DIR, filename)

    if not os.path.exists(path):
        return None

    try:
        return pd.read_csv(path)
    except Exception:
        return None


def discover_prediction_file():
    files = glob.glob(
        os.path.join(BASE_DIR, "reports", "**", "*.csv"),
        recursive=True
    )

    for path in files:
        if "next_day_predictions" in path.lower():
            continue

        try:
            df = pd.read_csv(path, nrows=5)
        except Exception:
            continue

        company_col = find_column(
            df, ["Company", "Stock", "Company_Name"]
        )
        actual_col = find_column(
            df,
            [
                "Actual_Close",
                "Actual_Next_Close",
                "Actual",
                "Actual_Value",
                "y_true"
            ]
        )
        predicted_col = find_column(
            df,
            [
                "Predicted_Close",
                "Predicted_Next_Close",
                "Predicted",
                "Predicted_Value",
                "y_pred"
            ]
        )

        if company_col and actual_col and predicted_col:
            try:
                return pd.read_csv(path), path
            except Exception:
                continue

    return None, None


def render_dashboard_performance():

    st.divider()

    st.header("Stock Prediction Performance Dashboard")

    st.write(
        "Evaluate the machine learning models using historical test "
        "predictions and model evaluation reports."
    )

    company_errors = load_report("company_model_errors.csv")
    overall = load_report("overall_model_evaluation.csv")
    baseline = load_report("baseline_comparison.csv")
    difficulty = load_report("company_difficulty_analysis.csv")

    # --------------------------------------------------
    # 1. OVERALL MODEL PERFORMANCE
    # --------------------------------------------------

    st.subheader("1. Overall Model Performance")

    if overall is not None and not overall.empty:

        st.dataframe(overall, width="stretch")

        model_col = find_column(overall, ["Model", "Algorithm"])
        mae_col = find_column(overall, ["MAE", "Mean_Absolute_Error"])
        rmse_col = find_column(overall, ["RMSE", "Root_Mean_Squared_Error"])

        if model_col and mae_col:
            chart_data = overall.copy()
            chart_data[mae_col] = pd.to_numeric(
                chart_data[mae_col], errors="coerce"
            )
            chart_data = chart_data.dropna(subset=[mae_col])

            if not chart_data.empty:
                fig = px.bar(
                    chart_data,
                    x=model_col,
                    y=mae_col,
                    title="Model Comparison - MAE",
                    text_auto=".3f"
                )
                st.plotly_chart(fig, width="stretch")

        if model_col and rmse_col:
            chart_data = overall.copy()
            chart_data[rmse_col] = pd.to_numeric(
                chart_data[rmse_col], errors="coerce"
            )
            chart_data = chart_data.dropna(subset=[rmse_col])

            if not chart_data.empty:
                fig = px.bar(
                    chart_data,
                    x=model_col,
                    y=rmse_col,
                    title="Model Comparison - RMSE",
                    text_auto=".3f"
                )
                st.plotly_chart(fig, width="stretch")

    else:
        st.warning(
            "Overall model evaluation report was not found."
        )

    # --------------------------------------------------
    # 2. BEST MODEL PER COMPANY
    # --------------------------------------------------

    st.subheader("2. Best Performing Model Per Company")

    if company_errors is not None and not company_errors.empty:

        company_col = find_column(
            company_errors, ["Company", "Stock", "Company_Name"]
        )
        model_col = find_column(
            company_errors, ["Model", "Algorithm"]
        )
        mae_col = find_column(
            company_errors, ["MAE", "Mean_Absolute_Error"]
        )
        rmse_col = find_column(
            company_errors, ["RMSE", "Root_Mean_Squared_Error"]
        )

        if company_col and model_col and mae_col:

            best_data = company_errors.copy()

            best_data[mae_col] = pd.to_numeric(
                best_data[mae_col], errors="coerce"
            )

            best_data = best_data.dropna(subset=[mae_col])

            if not best_data.empty:
                best_models = (
                    best_data.sort_values(mae_col)
                    .groupby(company_col, as_index=False)
                    .first()
                )

                display_cols = [company_col, model_col, mae_col]

                if rmse_col:
                    display_cols.append(rmse_col)

                st.dataframe(
                    best_models[display_cols],
                    width="stretch"
                )

                fig = px.bar(
                    best_models,
                    x=company_col,
                    y=mae_col,
                    color=model_col,
                    title="Best Model MAE by Company",
                    text_auto=".3f"
                )

                st.plotly_chart(fig, width="stretch")

        else:
            st.warning(
                "Could not identify the company, model and MAE columns "
                "in company_model_errors.csv."
            )
            st.dataframe(company_errors, width="stretch")

    else:
        st.warning(
            "Company model errors report was not found."
        )

    # --------------------------------------------------
    # 3. ACTUAL VS PREDICTED
    # --------------------------------------------------

    st.subheader("3. Actual vs Predicted Values")

    predictions, prediction_path = discover_prediction_file()

    if predictions is not None and not predictions.empty:

        company_col = find_column(
            predictions, ["Company", "Stock", "Company_Name"]
        )
        actual_col = find_column(
            predictions,
            [
                "Actual_Close",
                "Actual_Next_Close",
                "Actual",
                "Actual_Value",
                "y_true"
            ]
        )
        predicted_col = find_column(
            predictions,
            [
                "Predicted_Close",
                "Predicted_Next_Close",
                "Predicted",
                "Predicted_Value",
                "y_pred"
            ]
        )
        date_col = find_column(
            predictions, ["Date", "Prediction_Date", "Target_Date"]
        )
        model_col = find_column(
            predictions, ["Model", "Algorithm"]
        )

        if company_col and actual_col and predicted_col:

            st.caption(
                "Prediction source: "
                + os.path.relpath(prediction_path, BASE_DIR)
            )

            companies = sorted(
                predictions[company_col].dropna().astype(str).unique()
            )

            selected_company = st.selectbox(
                "Select company for prediction analysis",
                companies,
                key="task16_prediction_company"
            )

            company_data = predictions[
                predictions[company_col].astype(str) == selected_company
            ].copy()

            company_data[actual_col] = pd.to_numeric(
                company_data[actual_col], errors="coerce"
            )
            company_data[predicted_col] = pd.to_numeric(
                company_data[predicted_col], errors="coerce"
            )

            company_data = company_data.dropna(
                subset=[actual_col, predicted_col]
            )

            if not company_data.empty:

                company_data["Prediction_Error"] = (
                    company_data[predicted_col]
                    - company_data[actual_col]
                )

                company_data["Absolute_Error"] = (
                    company_data["Prediction_Error"].abs()
                )

                mae_value = company_data["Absolute_Error"].mean()
                rmse_value = (
                    company_data["Prediction_Error"].pow(2).mean()
                ) ** 0.5

                col1, col2, col3 = st.columns(3)

                col1.metric("Prediction Records", len(company_data))
                col2.metric("MAE", f"{mae_value:.4f}")
                col3.metric("RMSE", f"{rmse_value:.4f}")

                if date_col:
                    company_data[date_col] = pd.to_datetime(
                        company_data[date_col], errors="coerce"
                    )
                    company_data = company_data.sort_values(date_col)

                    fig = px.line(
                        company_data,
                        x=date_col,
                        y=[actual_col, predicted_col],
                        title=f"{selected_company}: Actual vs Predicted",
                        labels={"value": "Stock Price", "variable": "Series"}
                    )
                    st.plotly_chart(fig, width="stretch")

                else:
                    company_data = company_data.reset_index(drop=True)
                    company_data["Prediction_Number"] = (
                        company_data.index + 1
                    )

                    fig = px.line(
                        company_data,
                        x="Prediction_Number",
                        y=[actual_col, predicted_col],
                        title=f"{selected_company}: Actual vs Predicted",
                        labels={
                            "value": "Stock Price",
                            "variable": "Series"
                        }
                    )
                    st.plotly_chart(fig, width="stretch")

                error_fig = px.histogram(
                    company_data,
                    x="Prediction_Error",
                    nbins=30,
                    title="Prediction Error Distribution"
                )

                st.plotly_chart(error_fig, width="stretch")

                st.write("Prediction Details")

                display_cols = [actual_col, predicted_col]

                if date_col:
                    display_cols.insert(0, date_col)

                if model_col:
                    display_cols.append(model_col)

                display_cols.extend(
                    ["Prediction_Error", "Absolute_Error"]
                )

                st.dataframe(
                    company_data[display_cols],
                    width="stretch"
                )

            else:
                st.warning(
                    "No valid actual and predicted values were found "
                    "for this company."
                )

    else:
        st.warning(
            "No historical actual-versus-predicted CSV was detected. "
            "The model evaluation reports can still be viewed above. "
            "The next-day prediction report is intentionally excluded "
            "because it does not contain historical test actual values."
        )

    # --------------------------------------------------
    # 4. BASELINE COMPARISON
    # --------------------------------------------------

    st.subheader("4. Machine Learning vs Baseline")

    if baseline is not None and not baseline.empty:
        st.dataframe(baseline, width="stretch")
    else:
        st.info("Baseline comparison report is not available.")

    # --------------------------------------------------
    # 5. COMPANY DIFFICULTY ANALYSIS
    # --------------------------------------------------

    st.subheader("5. Company Prediction Difficulty Analysis")

    if difficulty is not None and not difficulty.empty:
        st.dataframe(difficulty, width="stretch")
    else:
        st.info("Company difficulty analysis report is not available.")

    st.caption(
        "Note: Lower MAE and RMSE indicate smaller prediction errors. "
        "Historical model performance does not guarantee future accuracy. "
        "This dashboard is for educational analysis, not investment advice."
    )
