# ==============================================================================
# AI-Driven GRC Probabilistic Agent - Interactive Streamlit Web Application
# Ready-to-deploy single-file application for Streamlit Community Cloud & Google Sites
# ==============================================================================

import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from scipy.stats import lognorm
from dataclasses import dataclass, asdict
from typing import Tuple, List

# ------------------------------------------------------------------------------
# 1. STREAMLIT PAGE CONFIGURATION & CUSTOM CSS FOR EMBEDDING
# ------------------------------------------------------------------------------
st.set_page_config(
    page_title="AI GRC Probabilistic Risk Agent",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for executive aesthetics and seamless iframe embedding in Google Sites
st.markdown("""
<style>
    /* Remove padding for tight iframe fitting */
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2rem;
        padding-left: 2rem;
        padding-right: 2rem;
    }
    /* Executive Metric Card Styling */
    .metric-card {
        background-color: #f8f9fa;
        border-left: 5px solid #0d6efd;
        padding: 15px;
        border-radius: 8px;
        box-shadow: 0 2px 4px rgba(0,0,0,0.05);
    }
    .metric-title {
        font-size: 0.85rem;
        color: #6c757d;
        font-weight: 600;
        text-transform: uppercase;
    }
    .metric-value {
        font-size: 1.8rem;
        font-weight: 700;
        color: #212529;
    }
    /* Recommendation Alert Box */
    .alert-critical { background-color: #f8d7da; border-left: 5px solid #dc3545; color: #842029; padding: 15px; border-radius: 6px; }
    .alert-high { background-color: #fff3cd; border-left: 5px solid #ffc107; color: #664d03; padding: 15px; border-radius: 6px; }
    .alert-medium { background-color: #cff4fc; border-left: 5px solid #0dcaf0; color: #055160; padding: 15px; border-radius: 6px; }
    .alert-low { background-color: #d1e7dd; border-left: 5px solid #198754; color: #0f5132; padding: 15px; border-radius: 6px; }
</style>
""", unsafe_allow_html=True)


# ------------------------------------------------------------------------------
# 2. DATA CONTRACTS & SCHEMAS
# ------------------------------------------------------------------------------
@dataclass
class GRCControlInput:
    control_id: str
    control_name: str
    audit_narrative: str
    patch_latency_days: float
    past_audit_findings: float
    policy_alignment_score: float
    control_automation_ratio: float
    third_party_dependency: float


@dataclass
class ProbabilisticRiskAssessment:
    control_id: str
    control_name: str
    failure_probability: float
    log_odds: float
    expected_loss_usd: float
    var_95_loss_usd: float
    risk_score_100: float
    lifecycle_recommendation: str


# ------------------------------------------------------------------------------
# 3. PROBABILISTIC MATH ENGINE (LOGISTIC REGRESSION + MLE)
# ------------------------------------------------------------------------------
class ProbabilisticMathEngine:
    def __init__(self):
        self.scaler = StandardScaler()
        self.classifier = LogisticRegression(penalty='l2', C=1.0, random_state=42)
        self.mle_shape = None
        self.mle_loc = None
        self.mle_scale = None
        self._bootstrap_and_fit_models()

    def _bootstrap_and_fit_models(self):
        np.random.seed(42)
        n_samples = 500
        
        patch_latency = np.random.uniform(0, 120, n_samples)
        past_findings = np.random.poisson(lam=2.0, size=n_samples)
        policy_alignment = np.random.beta(a=5, b=2, size=n_samples)
        automation_ratio = np.random.uniform(0.0, 1.0, n_samples)
        third_party = np.random.binomial(n=1, p=0.3, size=n_samples)
        
        X_raw = np.column_stack([
            patch_latency, past_findings, policy_alignment, automation_ratio, third_party
        ])
        
        logits = (
            0.03 * patch_latency +
            0.45 * past_findings -
            2.5 * policy_alignment -
            1.2 * automation_ratio +
            0.8 * third_party - 0.5
        )
        probabilities = 1.0 / (1.0 + np.exp(-logits))
        y = np.random.binomial(n=1, p=probabilities)
        
        self.scaler.fit(X_raw)
        X_scaled = self.scaler.transform(X_raw)
        self.classifier.fit(X_scaled, y)
        
        historical_losses = np.random.lognormal(mean=10.5, sigma=1.2, size=300)
        self.mle_shape, self.mle_loc, self.mle_scale = lognorm.fit(historical_losses, floc=0)

    def predict_failure_probability(self, feature_vector: np.ndarray) -> Tuple[float, float]:
        vector_2d = feature_vector.reshape(1, -1)
        scaled_vector = self.scaler.transform(vector_2d)
        log_odds = float(self.classifier.decision_function(scaled_vector)[0])
        prob_failure = float(self.classifier.predict_proba(scaled_vector)[0][1])
        return prob_failure, log_odds

    def compute_mle_loss_metrics(self, prob_failure: float) -> Tuple[float, float]:
        expected_severity = lognorm.mean(self.mle_shape, self.mle_loc, self.mle_scale)
        expected_loss = prob_failure * expected_severity
        var_95_severity = lognorm.ppf(0.95, self.mle_shape, self.mle_loc, self.mle_scale)
        var_95_loss = prob_failure * var_95_severity
        return expected_loss, var_95_loss


# ------------------------------------------------------------------------------
# 4. SEMANTIC FEATURE EXTRACTOR & AGENT ORCHESTRATOR
# ------------------------------------------------------------------------------
class LLMSemanticExtractor:
    def __init__(self):
        self.critical_keywords = ["outdated", "delay", "vulnerability", "breach", "expired"]
        self.automation_keywords = ["automated", "scripted", "ci/cd", "continuous", "real-time"]

    def extract_features_from_narrative(self, input_data: GRCControlInput) -> np.ndarray:
        text = input_data.audit_narrative.lower()
        latency = input_data.patch_latency_days
        if any(kw in text for kw in self.critical_keywords) and latency == 0:
            latency = 45.0
            
        past_findings = input_data.past_audit_findings
        alignment = input_data.policy_alignment_score
        automation = input_data.control_automation_ratio
        if any(kw in text for kw in self.automation_keywords):
            automation = min(1.0, automation + 0.15)
            
        third_party = input_data.third_party_dependency
        return np.array([latency, past_findings, alignment, automation, third_party])


class GRCAgentOrchestrator:
    def __init__(self):
        self.extractor = LLMSemanticExtractor()
        self.math_engine = ProbabilisticMathEngine()

    def evaluate_control(self, control_input: GRCControlInput) -> ProbabilisticRiskAssessment:
        features = self.extractor.extract_features_from_narrative(control_input)
        prob_failure, log_odds = self.math_engine.predict_failure_probability(features)
        exp_loss, var_95_loss = self.math_engine.compute_mle_loss_metrics(prob_failure)
        
        severity_score = min(100.0, (np.log1p(exp_loss) / 12.0) * 100.0)
        composite_risk_score = round((prob_failure * 60.0) + (severity_score * 0.40), 2)
        
        if prob_failure >= 0.70:
            recommendation = "CRITICAL: Immediate control redesign required. Halt reliance and initiate emergency remediation."
        elif prob_failure >= 0.40:
            recommendation = "HIGH: Increase monitoring frequency. Conduct 2nd-line control validation within 14 days."
        elif prob_failure >= 0.20:
            recommendation = "MEDIUM: Control operating within acceptable risk tolerance. Schedule routine audit."
        else:
            recommendation = "LOW: Control highly resilient. Maintain automated continuous control monitoring (CCM)."
            
        return ProbabilisticRiskAssessment(
            control_id=control_input.control_id,
            control_name=control_input.control_name,
            failure_probability=round(prob_failure, 4),
            log_odds=round(log_odds, 4),
            expected_loss_usd=round(exp_loss, 2),
            var_95_loss_usd=round(var_95_loss, 2),
            risk_score_100=composite_risk_score,
            lifecycle_recommendation=recommendation
        )


# Cache orchestrator initialization so models train once per server boot
@st.cache_resource
def load_grc_agent():
    return GRCAgentOrchestrator()


# ------------------------------------------------------------------------------
# 5. USER INTERFACE & DASHBOARD RENDER
# ------------------------------------------------------------------------------
agent = load_grc_agent()

# Sidebar - Controls & Scenario Presets
st.sidebar.header("🛡️ GRC Scenario Presets")
preset_scenario = st.sidebar.selectbox(
    "Select a pre-configured control scenario:",
    [
        "Custom Control Input",
        "High Risk: Outdated IAM & Vendor Access",
        "Low Risk: Automated Database Encryption",
        "Medium Risk: Cloud Backup & Recovery"
    ]
)

# Preset scenario default values
if preset_scenario == "High Risk: Outdated IAM & Vendor Access":
    default_id = "CTRL-IAM-01"
    default_name = "Privileged Access Management & MFA"
    default_narrative = "Quarterly access review is outdated by 90 days with 4 past findings. External contractors retain root keys."
    default_latency = 90.0
    default_findings = 4
    default_alignment = 0.35
    default_automation = 0.10
    default_third_party = True
elif preset_scenario == "Low Risk: Automated Database Encryption":
    default_id = "CTRL-ENC-02"
    default_name = "Database Encryption at Rest & Key Rotation"
    default_narrative = "Keys rotated automatically via CI/CD pipeline. Continuous compliance with zero audit findings."
    default_latency = 5.0
    default_findings = 0
    default_alignment = 0.95
    default_automation = 0.90
    default_third_party = False
elif preset_scenario == "Medium Risk: Cloud Backup & Recovery":
    default_id = "CTRL-BCP-03"
    default_name = "Disaster Recovery & Secondary Failover"
    default_narrative = "Backup scripts active but slight delay in secondary region failover test. Vendor dependency noted."
    default_latency = 30.0
    default_findings = 1
    default_alignment = 0.70
    default_automation = 0.50
    default_third_party = True
else:
    default_id = "CTRL-SEC-10"
    default_name = "API Security & Rate Limiting"
    default_narrative = "API gateway configured with standard rate limits. Periodic manual reviews conducted."
    default_latency = 20.0
    default_findings = 1
    default_alignment = 0.75
    default_automation = 0.60
    default_third_party = False

# Application Header
st.title("🛡️ AI-Driven GRC Risk Probabilistic Agent")
st.markdown(
    "Synthesizing qualitative audit narratives with **Logistic Regression** and "
    "**Maximum Likelihood Estimation (MLE)** for quantitative GRC risk scope."
)

# Main Form & Columns
col_inputs, col_results = st.columns([1.1, 1.3], gap="large")

with col_inputs:
    st.subheader("📝 Control Metadata & Audit Evidence")
    
    ctrl_id = st.text_input("Control ID", value=default_id)
    ctrl_name = st.text_input("Control Name", value=default_name)
    audit_text = st.text_area("Audit Narrative / Evidence", value=default_narrative, height=100)
    
    st.subheader("⚙️ Quantitative Features")
    c1, c2 = st.columns(2)
    with c1:
        latency_val = st.number_input("Patch Latency (Days)", min_value=0.0, max_value=365.0, value=default_latency, step=5.0)
        findings_val = st.number_input("Past Audit Findings Count", min_value=0, max_value=20, value=default_findings, step=1)
    with c2:
        alignment_val = st.slider("Policy Alignment Score", min_value=0.0, max_value=1.0, value=default_alignment, step=0.05)
        automation_val = st.slider("Control Automation Ratio", min_value=0.0, max_value=1.0, value=default_automation, step=0.05)
        
    third_party_val = st.checkbox("Third Party / Vendor Dependency", value=default_third_party)

    # Process evaluation button
    evaluate_btn = st.button("🚀 Calculate Probabilistic Risk", type="primary", use_container_width=True)

# Process Evaluation
input_obj = GRCControlInput(
    control_id=ctrl_id,
    control_name=ctrl_name,
    audit_narrative=audit_text,
    patch_latency_days=latency_val,
    past_audit_findings=float(findings_val),
    policy_alignment_score=alignment_val,
    control_automation_ratio=automation_val,
    third_party_dependency=1.0 if third_party_val else 0.0
)

assessment = agent.evaluate_control(input_obj)

with col_results:
    st.subheader("📊 Assessment Summary & Output")
    
    # KPI Metric Grid
    m1, m2 = st.columns(2)
    with m1:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-title">P(Control Failure)</div>
            <div class="metric-value">{assessment.failure_probability * 100:.1f}%</div>
            <small style="color:#6c757d;">Logistic Log-Odds: {assessment.log_odds:+.2f}</small>
        </div>
        """, unsafe_allow_html=True)
    with m2:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-title">Composite Risk Score</div>
            <div class="metric-value">{assessment.risk_score_100:.1f} / 100</div>
            <small style="color:#6c757d;">Probability (60%) + Severity (40%)</small>
        </div>
        """, unsafe_allow_html=True)
        
    st.write("")
    m3, m4 = st.columns(2)
    with m3:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-title">MLE Expected Loss</div>
            <div class="metric-value">${assessment.expected_loss_usd:,.0f}</div>
            <small style="color:#6c757d;">Fitted Log-Normal Distribution</small>
        </div>
        """, unsafe_allow_html=True)
    with m4:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-title">95% Value-at-Risk (VaR)</div>
            <div class="metric-value">${assessment.var_95_loss_usd:,.0f}</div>
            <small style="color:#6c757d;">95th Percentile Severe Loss</small>
        </div>
        """, unsafe_allow_html=True)
        
    st.write("")
    
    # Lifecycle Alert Box
    if assessment.failure_probability >= 0.70:
        alert_class = "alert-critical"
    elif assessment.failure_probability >= 0.40:
        alert_class = "alert-high"
    elif assessment.failure_probability >= 0.20:
        alert_class = "alert-medium"
    else:
        alert_class = "alert-low"
        
    st.markdown(f"""
    <div class="{alert_class}">
        <strong>Operational Lifecycle Action:</strong><br>
        {assessment.lifecycle_recommendation}
    </div>
    """, unsafe_allow_html=True)
    
    # Plotly Gauge Chart for Probability
    fig_gauge = go.Figure(go.Indicator(
        mode="gauge+number",
        value=assessment.failure_probability * 100,
        domain={'x': [0, 1], 'y': [0, 1]},
        title={'text': "Control Failure Probability (%)", 'font': {'size': 14}},
        gauge={
            'axis': {'range': [0, 100], 'tickwidth': 1, 'tickcolor': "darkblue"},
            'bar': {'color': "#dc3545" if assessment.failure_probability >= 0.5 else "#0d6efd"},
            'bgcolor': "white",
            'borderwidth': 2,
            'bordercolor': "gray",
            'steps': [
                {'range': [0, 20], 'color': '#d1e7dd'},
                {'range': [20, 40], 'color': '#cff4fc'},
                {'range': [40, 70], 'color': '#fff3cd'},
                {'range': [70, 100], 'color': '#f8d7da'}
            ]
        }
    ))
    fig_gauge.update_layout(height=230, margin=dict(l=20, r=20, t=30, b=20))
    st.plotly_chart(fig_gauge, use_container_width=True)

# Footer Expander - Google Sites Integration Instructions
with st.expander("🔗 How to Embed this Agent in Google Sites"):
    st.markdown("""
    ### 3-Step Integration Guide for Google Sites:
    1. **Deploy to Streamlit Cloud**:
       - Push `app.py` to your GitHub repository.
       - Go to [share.streamlit.io](https://share.streamlit.io/) and deploy the repo.
       - Copy your live public app URL (e.g., `https://your-app-name.streamlit.app`).

    2. **Embed in Google Sites**:
       - Open your Google Sites editor.
       - Click **Insert** → **Embed**.
       - Paste your Streamlit URL into the **By URL** tab.
       - Click **Insert** and drag the edges to expand the iframe to full width.

    3. **Allow Public Access**:
       - Ensure your Streamlit Cloud app setting is set to **Public** so site visitors can interact with the agent seamlessly.
    """)
