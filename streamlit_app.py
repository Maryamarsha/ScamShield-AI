import json
import streamlit as st

from scamshield_web import (
    HTML,
    analyze_sms,
    analyze_job
)


# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="ScamShield AI | Digital Safety",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="collapsed"
)


# ==========================================
# 2. PAGE STYLING
# ==========================================

st.markdown(
    """
    <style>
    .stApp {
        background: #f5f5ff;
    }

    .block-container {
        padding-top: 0rem !important;
        padding-bottom: 0rem !important;
        padding-left: 0rem !important;
        padding-right: 0rem !important;
        max-width: 100% !important;
    }

    header[data-testid="stHeader"] {
        display: none;
    }

    #MainMenu {
        visibility: hidden;
    }

    footer {
        visibility: hidden;
    }
    </style>
    """,
    unsafe_allow_html=True
)


# ==========================================
# 3. SESSION MANAGEMENT
# ==========================================

if "scan_response" not in st.session_state:
    st.session_state.scan_response = None


# ==========================================
# 4. PREDICTION ENGINE
# ==========================================

def process_scan():

    request_data = st.session_state.scamshield.scan

    if not isinstance(request_data, dict):
        return

    request_id = request_data.get("id")
    data = request_data.get("payload", {})

    try:

        if not isinstance(data, dict):
            raise ValueError("Invalid input")

        mode = data.get("mode", "")
        description = data.get("description", "")

        if not isinstance(description, str):
            raise ValueError("Invalid description")

        if not description.strip():
            raise ValueError("Empty description")

        if len(json.dumps(data)) > 100000:
            raise ValueError("Input too large")

        if mode == "sms":

            result = analyze_sms(
                description.strip()
            )

        elif mode == "job":

            result = analyze_job(data)

        else:

            raise ValueError("Unknown scanner")

        st.session_state.scan_response = {
            "id": request_id,
            "ok": True,
            "result": json.loads(
                json.dumps(
                    result,
                    default=lambda value: value.item(),
                    allow_nan=False
                )
            )
        }

    except Exception as error:

        print("Scan error:", type(error).__name__)

        st.session_state.scan_response = {
            "id": request_id,
            "ok": False,
            "result": {
                "error": (
                    "Unable to complete the scan. "
                    "Please check your input and try again."
                )
            }
        }


# ==========================================
# 5. JAVASCRIPT CONNECTION
# ==========================================

BRIDGE = """
<script>

(function() {

    const originalFetch = window.fetch.bind(window);

    const pendingScans = new Map();

    window.addEventListener("message", function(event) {

        if (event.source !== window.parent) return;

        const message = event.data;

        if (!message || message.kind !== "scan-result") {
            return;
        }

        const pending = pendingScans.get(message.id);

        if (!pending) return;

        clearTimeout(pending.timer);

        pending.resolve(
            new Response(
                JSON.stringify(message.result),
                {
                    status: message.ok ? 200 : 400,
                    headers: {
                        "Content-Type": "application/json"
                    }
                }
            )
        );

        pendingScans.delete(message.id);

    });

    window.fetch = function(url, options = {}) {

        if (url !== "/predict") {
            return originalFetch(url, options);
        }

        return new Promise(function(resolve, reject) {

            const id = crypto.randomUUID();

            const timer = setTimeout(function() {

                pendingScans.delete(id);

                reject(
                    new Error("Scan timed out")
                );

            }, 90000);

            pendingScans.set(id, {
                resolve: resolve,
                timer: timer
            });

            window.parent.postMessage({
                kind: "scamshield-scan",
                id: id,
                payload: JSON.parse(options.body)
            }, "*");

        });

    };

})();

</script>
"""


# ==========================================
# 6. REUSE ORIGINAL WEBSITE
# ==========================================

website = HTML.replace(
    "</head>",
    BRIDGE + "</head>",
    1
)

website = website.replace(
    "Processed locally on your computer.",
    "Text is sent to the server for analysis. "
    "Remove personal details before scanning."
)


# ==========================================
# 7. STREAMLIT CUSTOM COMPONENT
# ==========================================

scamshield_component = st.components.v2.component(

    "scamshield_website",

    js="""

    export default function(component) {

        const {
            parentElement,
            data,
            setTriggerValue
        } = component;

        let frame = parentElement.querySelector(
            "#scamshield-frame"
        );

        if (!frame) {

            frame = document.createElement("iframe");

            frame.id = "scamshield-frame";

            frame.title = "ScamShield AI";

            frame.style.width = "100%";
            frame.style.height = "100dvh";
            frame.style.border = "none";
            frame.style.display = "block";

            frame.setAttribute(
                "sandbox",
                "allow-scripts allow-forms allow-popups"
            );

            frame.srcdoc = data.website;

            parentElement.appendChild(frame);

        }

        function receiveScan(event) {

            if (event.source !== frame.contentWindow) {
                return;
            }

            const message = event.data;

            if (
                message &&
                message.kind === "scamshield-scan"
            ) {

                setTriggerValue("scan", {
                    id: message.id,
                    payload: message.payload
                });

            }

        }

        window.addEventListener(
            "message",
            receiveScan
        );

        if (data.response) {

            frame.contentWindow.postMessage({

                kind: "scan-result",

                id: data.response.id,

                ok: data.response.ok,

                result: data.response.result

            }, "*");

        }

        return function() {

            window.removeEventListener(
                "message",
                receiveScan
            );

        };

    }

    """
)


# ==========================================
# 8. DISPLAY WEBSITE
# ==========================================

scamshield_component(

    key="scamshield",

    data={
        "website": website,
        "response": st.session_state.scan_response
    },

    on_scan_change=process_scan

)
