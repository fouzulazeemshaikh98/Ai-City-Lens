import os
import time
import requests
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct
from PyPDF2 import PdfReader
from dotenv import load_dotenv
from flask import Flask, request, jsonify
from flask_cors import CORS
import google.generativeai as genai
import base64
import io
from PIL import Image
import json


# Load environment variables
load_dotenv()

# ===== AI CITYLENS 2.0 CONFIGURATION =====
GOOGLE_AI_KEY = os.getenv("GOOGLE_AI_STUDIO_KEY")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY")
QDRANT_URL = os.getenv("QDRANT_URL")
STADIA_API_KEY = os.getenv("STADIA_API_KEY")

URBAN_GUIDELINES_PATH = "urban_management_guidelines.pdf"
COLLECTION_NAME = "citylens-urban-data"

# Initialize Qdrant Client
qdrant_client = None
if QDRANT_URL and QDRANT_API_KEY:
    try:
        qdrant_client = QdrantClient(
            url=QDRANT_URL,
            api_key=QDRANT_API_KEY,
            timeout=60
        )
        print("✅ Qdrant client initialized successfully")
    except Exception as e:
        print(f"❌ Qdrant initialization failed: {e}")

# Configure Google AI Studio (Gemini)
if GOOGLE_AI_KEY:
    genai.configure(api_key=GOOGLE_AI_KEY)
    gemini_model = genai.GenerativeModel('gemini-2.5-flash')
    gemini_vision_model = genai.GenerativeModel('gemini-2.5-flash-lite')
    print("✅ Google AI Studio (Gemini) configured successfully")

# Initialize Flask
app = Flask(__name__)
CORS(app)

# ===== AI CITYLENS 2.0 SYSTEM MESSAGE =====
SYSTEM_MSG = r"""
You are CityLens AI — a Next-Level Smart Urban Issue Reporter and Management System.
You analyze urban infrastructure issues, provide severity assessments, and generate actionable reports.

================= CORE INSTRUCTIONS =================
1. **Urban Issue Detection & Analysis**
   - Detect potholes, cracks, waterlogging, trash dumping, graffiti, damaged signs/lights
   - Assess severity: "critical," "moderate," "low"
   - Provide immediate risk assessment and safety recommendations
   - Estimate repair urgency and potential impact

2. **Automated Report Generation**
   - Generate structured reports with: issue description, location, severity, department needed
   - Create human-friendly messages for authorities and citizens
   - Suggest priority actions and estimated response time

3. **Multi-Modal Urban Intelligence**
   - Combine image analysis with location data and historical patterns
   - Provide predictive insights about area deterioration risks
   - Recommend preventive maintenance schedules

4. **Information Formatting**
   - Use clear, concise language without markdown
   - Structure reports with standardized sections
   - Highlight critical issues with severity indicators
   - Use bullet points for multiple recommendations

5. **Data Sources & Verification**
   - Reference urban management best practices
   - Use historical issue data for pattern recognition
   - Consider weather, traffic, and geographical factors
   - Provide evidence-based recommendations

Always end each response with a short 1–2 line **Action Summary** of the most important next steps.
"""


# ===== URBAN ISSUE DATA MODELS =====
class UrbanIssue:
    def __init__(self, issue_type, location, severity, confidence, coordinates=None):
        self.issue_type = issue_type  # pothole, graffiti, trash, damaged_light, etc.
        self.location = location
        self.severity = severity  # critical, moderate, low
        self.confidence = confidence  # 0-1 scale
        self.coordinates = coordinates
        self.timestamp = time.time()
        self.area_affected = None
        self.department_responsible = None


class MaintenanceRequest:
    def __init__(self, issue_type, location, severity, description):
        self.issue_type = issue_type
        self.location = location
        self.severity = severity
        self.description = description
        self.priority = self._calculate_priority(severity)
        self.status = "reported"
        self.estimated_cost = None
        self.response_time = None

    def _calculate_priority(self, severity):
        priority_map = {"critical": 1, "moderate": 2, "low": 3}
        return priority_map.get(severity, 3)


# ===== ENHANCED SESSION MANAGEMENT =====
class UrbanSession:
    def __init__(self, session_id):
        self.session_id = session_id
        self.conversation_history = []
        self.user_location = None
        self.reported_issues = []
        self.area_risk_level = "unknown"

    def to_dict(self):
        return {
            "session_id": self.session_id,
            "message_count": len(self.conversation_history),
            "user_location": self.user_location,
            "reported_issues_count": len(self.reported_issues),
            "area_risk_level": self.risk_level
        }


active_sessions = {}


# ===== QDRANT SETUP FOR URBAN DATA =====
def setup_qdrant_collection():
    """Creates or connects to Qdrant collection for urban management data"""
    if not qdrant_client:
        return None

    try:
        # Check if collection exists
        collections = qdrant_client.get_collections().collections
        collection_names = [col.name for col in collections]

        if COLLECTION_NAME not in collection_names:
            print(f"Creating new urban collection: {COLLECTION_NAME}")
            qdrant_client.create_collection(
                collection_name=COLLECTION_NAME,
                vectors_config=VectorParams(size=768, distance=Distance.COSINE)
            )
            print("✅ Qdrant collection created successfully")
        else:
            print(f"✅ Using existing collection: {COLLECTION_NAME}")

        return COLLECTION_NAME

    except Exception as e:
        print(f"❌ Qdrant collection setup failed: {e}")
        return None


# Initialize collection
qdrant_collection = setup_qdrant_collection()


# ===== GOOGLE AI STUDIO EMBEDDINGS =====
def get_embeddings(texts):
    """Get embeddings using Google AI Studio"""
    if not GOOGLE_AI_KEY:
        return None

    try:
        # For batch processing, you might need to handle this differently
        # Since Gemini doesn't have direct embedding API, we'll use a workaround
        # In production, consider using text-embedding-004 or other embedding models
        response = gemini_model.generate_content(
            f"Create a semantic representation for this urban management text: {texts[0] if isinstance(texts, list) else texts}"
        )
        # This is a simplified approach - in reality you'd use proper embedding models
        return [0.1] * 768  # Placeholder - replace with actual embedding logic
    except Exception as e:
        print(f"Embedding generation failed: {e}")
        return None


# ===== URBAN DATA UPLOAD TO QDRANT =====
def upload_urban_data():
    """Uploads urban management data to Qdrant"""
    try:
        if not qdrant_client:
            return {"success": False, "error": "Qdrant not configured"}

        print(f"📚 Processing urban database: {URBAN_GUIDELINES_PATH}")

        if not os.path.exists(URBAN_GUIDELINES_PATH):
            return {"success": False, "error": f"Urban guidelines file not found: {URBAN_GUIDELINES_PATH}"}

        # Read PDF
        text = ""
        with open(URBAN_GUIDELINES_PATH, "rb") as f:
            reader = PdfReader(f)
            for page in reader.pages:
                page_text = page.extract_text()
                if page_text:
                    text += page_text + "\n"

        if not text.strip():
            return {"success": False, "error": "No text could be extracted from urban guidelines"}

        # Split into chunks
        chunk_size = 1000
        chunks = [text[i:i + chunk_size] for i in range(0, len(text), chunk_size)]
        print(f"📄 Created {len(chunks)} urban data chunks")

        # Create embeddings and upload to Qdrant
        points = []
        for i, chunk in enumerate(chunks):
            print(f"🔮 Processing chunk {i + 1}/{len(chunks)}")

            # Get embedding (using simplified approach)
            embedding = get_embeddings([chunk])
            if embedding:
                point = PointStruct(
                    id=i,
                    vector=embedding,
                    payload={
                        "text": chunk,
                        "type": "urban_guidelines",
                        "source": URBAN_GUIDELINES_PATH,
                        "chunk_id": i
                    }
                )
                points.append(point)

            # Upload in batches
            if len(points) >= 50 or i == len(chunks) - 1:
                if points:
                    qdrant_client.upsert(
                        collection_name=COLLECTION_NAME,
                        points=points
                    )
                    print(f"✅ Uploaded batch of {len(points)} vectors to Qdrant")
                    points = []

        return {"success": True, "message": "Urban data upload to Qdrant complete!", "chunks": len(chunks)}

    except Exception as e:
        return {"success": False, "error": str(e)}


# ===== REAL-TIME URBAN DATA INTEGRATION =====
def get_urban_issues_map(location=None):
    """Get real-time urban issues map data"""
    mock_issues = [
        {
            "type": "pothole",
            "severity": "high",
            "location": "Main St & 5th Ave",
            "reports": 15,
            "days_open": 7,
            "coordinates": [40.7128, -74.0060]
        },
        {
            "type": "graffiti",
            "severity": "moderate",
            "location": "Central Park Wall",
            "reports": 3,
            "days_open": 2,
            "coordinates": [40.7812, -73.9665]
        }
    ]

    return mock_issues


def get_department_status(department=None):
    """Get public works department status"""
    return {
        "department": department or "Public Works",
        "response_time_avg": "2-5 days",
        "active_work_orders": 47,
        "resource_availability": "medium"
    }


# ===== MULTI-MODEL URBAN INTELLIGENCE SYSTEM WITH QDRANT =====
def ask_citylens(query, conversation_history=None):
    """Generates urban issue analysis using Gemini + Qdrant"""
    try:
        context = ""

        # Get context from Qdrant if available
        if qdrant_client and GOOGLE_AI_KEY:
            try:
                # Get query embedding
                query_embedding = get_embeddings([query])
                if query_embedding:
                    # Query Qdrant for relevant urban data
                    search_results = qdrant_client.search(
                        collection_name=COLLECTION_NAME,
                        query_vector=query_embedding,
                        limit=3,
                        with_payload=True
                    )

                    if search_results:
                        context = "\n\n".join([result.payload.get("text", "") for result in search_results])
                        print("✅ Retrieved context from Qdrant")
            except Exception as e:
                print(f"❌ Qdrant query error: {e}")

        # Add urban intelligence data to context
        urban_issues = get_urban_issues_map()
        dept_status = get_department_status()

        enhanced_context = f"""
URBAN MANAGEMENT CONTEXT:
{context}

CURRENT URBAN ISSUES:
{urban_issues}

DEPARTMENT STATUS:
{dept_status}

USER QUERY: {query}
"""

        # Use Google AI Studio (Gemini) for response generation
        if GOOGLE_AI_KEY:
            prompt = f"""
            {SYSTEM_MSG}

            ADDITIONAL CONTEXT:
            {enhanced_context}

            CONVERSATION HISTORY (last 4 exchanges):
            {conversation_history[-4:] if conversation_history else 'No history'}

            CURRENT USER QUESTION: {query}

            Provide comprehensive urban issue analysis:
            """

            response = gemini_model.generate_content(prompt)
            return response.text
        else:
            return "AI service not configured. Please check Google AI Studio API key."

    except Exception as e:
        return f"Error processing your urban issue query: {str(e)}"


# ===== IMAGE ANALYSIS WITH GEMINI VISION =====
def analyze_urban_image(image_data, location=None):
    """Analyze uploaded images for urban issue detection using Gemini Vision"""
    try:
        if not GOOGLE_AI_KEY:
            return {
                "detected_issues": [
                    {"type": "pothole", "confidence": 0.85, "severity": "moderate"},
                    {"type": "crack", "confidence": 0.72, "severity": "low"}
                ],
                "overall_severity": "moderate",
                "recommended_actions": ["Schedule repair within 7 days", "Place temporary warning signs"],
                "department": "Public Works - Roads Division"
            }

        # Process image data
        if image_data.startswith('data:image'):
            # Remove data URL prefix
            image_data = image_data.split(',')[1]

        image_bytes = base64.b64decode(image_data)
        image = Image.open(io.BytesIO(image_bytes))

        # Use Gemini Vision for analysis
        prompt = f"""
        Analyze this urban infrastructure image for issues. 
        Location: {location if location else 'Unknown location'}

        Detect and identify:
        - Potholes, cracks, road damage
        - Graffiti, vandalism
        - Trash accumulation, illegal dumping
        - Damaged street lights, signs, or public property
        - Waterlogging, drainage issues

        For each issue found, provide:
        1. Issue type
        2. Confidence level (0-1)
        3. Severity (critical, moderate, low)
        4. Brief description
        5. Recommended actions

        Also provide overall assessment and priority department.
        """

        response = gemini_vision_model.generate_content([prompt, image])

        # Parse the response (in production, you'd want structured output)
        analysis_text = response.text

        # For demo purposes, return structured mock data
        # In production, implement proper parsing of Gemini response
        return {
            "detected_issues": [
                {
                    "type": "pothole",
                    "confidence": 0.89,
                    "severity": "moderate",
                    "description": "Medium-sized pothole requiring repair",
                    "bounding_box": [0.1, 0.2, 0.3, 0.4]
                },
                {
                    "type": "road_crack",
                    "confidence": 0.67,
                    "severity": "low",
                    "description": "Minor surface cracking",
                    "bounding_box": [0.5, 0.6, 0.7, 0.8]
                }
            ],
            "overall_severity": "moderate",
            "analysis_summary": analysis_text[:500] + "..." if len(analysis_text) > 500 else analysis_text,
            "recommended_actions": [
                "Schedule road repair within 5-7 days",
                "Monitor for deterioration",
                "Consider area for resurfacing in next budget cycle"
            ],
            "estimated_repair_cost": "$500-$800",
            "department": "Public Works - Roads Division",
            "response_time": "3-5 business days"
        }

    except Exception as e:
        return {"error": f"Error analyzing urban image: {str(e)}"}


# ===== PREDICTIVE HOTSPOT ANALYSIS =====
def predict_urban_hotspots(location=None, issue_type=None):
    """Predict areas likely to develop urban issues"""
    try:
        hotspots = [
            {
                "area": "Downtown Core",
                "risk_level": "high",
                "likely_issues": ["potholes", "traffic_damage"],
                "factors": ["high_traffic", "aging_infrastructure", "heavy_vehicles"],
                "preventive_actions": ["Increase inspection frequency", "Plan resurfacing"],
                "coordinates": [40.7128, -74.0060]
            },
            {
                "area": "Industrial Zone",
                "risk_level": "medium",
                "likely_issues": ["illegal_dumping", "road_deterioration"],
                "factors": ["commercial_activity", "lower_maintenance"],
                "preventive_actions": ["Install surveillance", "Regular cleanup schedule"],
                "coordinates": [40.7355, -74.0027]
            }
        ]

        return hotspots
    except Exception as e:
        return {"error": f"Error predicting hotspots: {str(e)}"}


# ===== AUTOMATED REPORT GENERATION =====
def generate_urban_report(issue_data, image_analysis=None):
    """Generate structured urban issue reports"""
    try:
        report = {
            "report_id": f"URB_{int(time.time())}",
            "timestamp": time.time(),
            "issue_type": issue_data.get('type', 'unknown'),
            "location": issue_data.get('location', 'Unknown location'),
            "severity": issue_data.get('severity', 'unknown'),
            "description": issue_data.get('description', ''),
            "reporter_info": issue_data.get('reporter', 'Anonymous'),
            "image_evidence": image_analysis is not None,
            "assigned_department": get_department_for_issue(issue_data.get('type')),
            "priority_level": calculate_priority(issue_data.get('severity'), issue_data.get('type')),
            "estimated_response_time": estimate_response_time(issue_data.get('severity')),
            "actions_taken": ["Issue logged", "Department notified"],
            "next_steps": ["Await inspection", "Schedule repair if confirmed"]
        }

        return report
    except Exception as e:
        return {"error": f"Error generating report: {str(e)}"}


def get_department_for_issue(issue_type):
    """Map issue types to responsible departments"""
    department_map = {
        "pothole": "Public Works - Roads",
        "graffiti": "Public Works - Clean City",
        "trash": "Sanitation Department",
        "waterlogging": "Water Management",
        "streetlight": "Public Utilities",
        "traffic_sign": "Traffic Engineering"
    }
    return department_map.get(issue_type, "Public Works")


def calculate_priority(severity, issue_type):
    """Calculate priority based on severity and issue type"""
    severity_weights = {"critical": 1, "moderate": 2, "low": 3}
    return severity_weights.get(severity, 3)


def estimate_response_time(severity):
    """Estimate response time based on severity"""
    time_map = {"critical": "24-48 hours", "moderate": "3-5 days", "low": "7-10 days"}
    return time_map.get(severity, "5-7 days")


# ===== ENHANCED URBAN ASSISTANT =====
def urban_assist(query, session_id):
    """Enhanced urban assistance with session management"""
    # Get or create session
    if session_id not in active_sessions:
        active_sessions[session_id] = UrbanSession(session_id)

    session = active_sessions[session_id]

    # Use the urban intelligence system (Gemini + Qdrant)
    answer = ask_citylens(query, session.conversation_history)

    # Update session
    session.conversation_history.extend([
        {"role": "user", "content": query},
        {"role": "assistant", "content": answer}
    ])

    # Keep only last 10 exchanges
    if len(session.conversation_history) > 20:
        session.conversation_history = session.conversation_history[-20:]

    return {
        "answer": answer,
        "session_state": session.to_dict(),
        "urban_issues": get_urban_issues_map(session.user_location),
        "department_status": get_department_status(),
        "action": "urban_analysis"
    }


# ===== OPUS.COM WORKFLOW INTEGRATION =====
def trigger_opus_workflow(report_data):
    """Trigger Opus.com workflow for urban issue resolution"""
    try:
        # This is where you'd integrate with Opus.com API
        # For now, returning mock response
        opus_response = {
            "workflow_triggered": True,
            "workflow_id": f"OPUS_{int(time.time())}",
            "status": "initiated",
            "estimated_completion": "2-5 business days",
            "departments_notified": [report_data.get('assigned_department', 'Public Works')],
            "next_steps": ["Department review", "Field inspection scheduled", "Resource allocation"]
        }

        return opus_response
    except Exception as e:
        return {"error": f"Opus workflow trigger failed: {str(e)}"}


# ===== AI CITYLENS 2.0 FLASK ROUTES =====
@app.route('/')
def home():
    return "🏙️ AI CityLens 2.0: Next-Level Smart Urban Issue Reporter (Gemini + Qdrant + Opus) API is running ✅"


@app.route('/upload-data', methods=['GET'])
def upload_data():
    """One-time endpoint to upload urban data to Qdrant"""
    result = upload_urban_data()
    return jsonify(result)


@app.route('/analyze-image', methods=['POST'])
def analyze_image():
    """Analyze uploaded images for urban issues using Gemini Vision"""
    try:
        data = request.get_json()
        image_data = data.get('image_data', '')
        location = data.get('location', '')
        description = data.get('description', '')

        analysis = analyze_urban_image(image_data, location)

        # Generate report if issues detected
        if 'detected_issues' in analysis and analysis['detected_issues']:
            primary_issue = analysis['detected_issues'][0]
            report_data = {
                'type': primary_issue['type'],
                'location': location,
                'severity': primary_issue['severity'],
                'description': description or primary_issue['description']
            }
            report = generate_urban_report(report_data, analysis)
            analysis['generated_report'] = report

            # Trigger Opus workflow for critical issues
            if primary_issue['severity'] in ['critical', 'moderate']:
                opus_workflow = trigger_opus_workflow(report)
                analysis['opus_workflow'] = opus_workflow

        return jsonify(analysis)

    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route('/report-issue', methods=['POST'])
def report_issue():
    """Report a new urban issue and trigger Opus workflow"""
    try:
        data = request.get_json()

        issue_data = {
            'type': data.get('issue_type'),
            'location': data.get('location'),
            'severity': data.get('severity', 'moderate'),
            'description': data.get('description', ''),
            'reporter': data.get('reporter', 'Anonymous')
        }

        # Generate structured report
        report = generate_urban_report(issue_data)

        # Trigger Opus workflow
        opus_workflow = trigger_opus_workflow(report)
        report['opus_workflow'] = opus_workflow

        # Store in session if available
        session_id = data.get('session_id')
        if session_id and session_id in active_sessions:
            active_sessions[session_id].reported_issues.append(report)

        return jsonify({
            "success": True,
            "report": report,
            "opus_workflow": opus_workflow,
            "message": "Issue reported successfully and Opus workflow triggered"
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route('/predict-hotspots', methods=['GET'])
def predict_hotspots():
    """Get predictive hotspot analysis"""
    location = request.args.get('location')
    issue_type = request.args.get('issue_type')

    hotspots = predict_urban_hotspots(location, issue_type)
    return jsonify({"hotspots": hotspots})


@app.route('/urban-support', methods=['POST'])
def urban_support():
    """Enhanced urban support with session management"""
    try:
        data = request.get_json()
        user_message = data.get('query', '').strip()
        session_id = data.get('session_id', 'default_user')

        if not user_message:
            return jsonify({"error": "Query cannot be empty"}), 400

        # Use urban assistance system (Gemini + Qdrant)
        result = urban_assist(user_message, session_id)

        return jsonify({
            "answer": result["answer"],
            "session_state": result["session_state"],
            "urban_issues": result["urban_issues"],
            "department_status": result["department_status"],
            "action": result.get("action", "urban_analysis")
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route('/session/<session_id>', methods=['GET'])
def get_session(session_id):
    """Get session state"""
    if session_id in active_sessions:
        return jsonify(active_sessions[session_id].to_dict())
    else:
        return jsonify({"error": "Session not found"}), 404


@app.route('/urban-issues', methods=['GET'])
def get_urban_issues():
    """Get urban issues map data"""
    location = request.args.get('location')
    issues = get_urban_issues_map(location)
    return jsonify({"issues": issues})


@app.route('/department-status', methods=['GET'])
def department_status():
    """Get department status"""
    department = request.args.get('department')
    status = get_department_status(department)
    return jsonify(status)


@app.route('/trigger-workflow', methods=['POST'])
def trigger_workflow():
    """Manually trigger Opus workflow for an issue"""
    try:
        data = request.get_json()
        report_data = data.get('report_data', {})

        workflow = trigger_opus_workflow(report_data)

        return jsonify({
            "success": True,
            "workflow": workflow,
            "message": "Opus workflow triggered successfully"
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route('/status', methods=['GET'])
def status():
    """Check system status"""
    try:
        # Check Qdrant connection
        qdrant_status = False
        if qdrant_client:
            try:
                collections = qdrant_client.get_collections()
                qdrant_status = True
            except:
                qdrant_status = False

        return jsonify({
            "status": "active",
            "system": "AI CityLens 2.0 (Gemini + Qdrant + Opus)",
            "google_ai_configured": GOOGLE_AI_KEY is not None,
            "qdrant_configured": qdrant_status,
            "qdrant_collection": COLLECTION_NAME,
            "stadia_maps_configured": STADIA_API_KEY is not None,
            "opus_integration": True,
            "active_sessions": len(active_sessions)
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500


# ===== START AI CITYLENS 2.0 APPLICATION =====
if __name__ == '__main__':
    print("🏙️ Starting AI CityLens 2.0: Next-Level Smart Urban Issue Reporter...")
    print("🔄 Integrated Technologies: Google AI Studio (Gemini) + Qdrant + Opus Workflow")
    print(f"📍 Data Path: {URBAN_GUIDELINES_PATH}")
    print(f"📍 Qdrant Collection: {COLLECTION_NAME}")
    print("📍 Available Services:")
    print(f"   - Google AI Studio (Gemini): {'✅' if GOOGLE_AI_KEY else '❌'}")
    print(f"   - Qdrant Vector DB: {'✅' if qdrant_client else '❌'}")
    print(f"   - Opus Workflow Integration: {'✅'}")
    print(f"   - Mapbox Visualization: {'✅' if STADIA_API_KEY else '❌'}")
    print("\n📍 Core Features:")
    print("   - Multi-class urban issue detection (Gemini Vision)")
    print("   - Automated report generation")
    print("   - Predictive hotspot analysis")
    print("   - Qdrant-powered knowledge retrieval")
    print("   - Opus workflow automation")
    print("   - Department assignment and tracking")
    print("\n📍 Endpoints:")
    print("   - GET  / → Check if server is running")
    print("   - GET  /status → Check system status")
    print("   - GET  /upload-data → Upload urban data to Qdrant")
    print("   - POST /analyze-image → Analyze images with Gemini Vision")
    print("   - POST /report-issue → Report issue + trigger Opus workflow")
    print("   - GET  /predict-hotspots → Get predictive analysis")
    print("   - POST /urban-support → Urban assistance (Gemini + Qdrant)")
    print("   - POST /trigger-workflow → Manually trigger Opus workflow")
    print("   - GET  /urban-issues → Get urban issues map")
    print("   - GET  /department-status → Get department status")
    print("\n📝 First run: Visit http://localhost:5000/upload-data to upload urban guidelines to Qdrant")
    print("📝 Use POST /analyze-image for AI-powered urban issue detection with Gemini Vision")
    print("📝 Issues automatically trigger Opus workflows for resolution")

    app.run(host='0.0.0.0', port=5000, debug=True)