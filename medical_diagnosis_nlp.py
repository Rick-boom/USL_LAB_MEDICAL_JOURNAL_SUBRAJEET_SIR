import os
import datetime
import numpy as np
import matplotlib.pyplot as plt

print("Loading heavy Medical AI models. This may take a moment (and will download files on the first run)...")

# Suppress some noisy warnings from PyTorch/Transformers if possible
import warnings
warnings.filterwarnings('ignore')

try:
    import torch
    from transformers import pipeline
    import easyocr
except ImportError:
    print("Error: Missing required libraries. Please ensure torch, transformers, and easyocr are installed.")
    exit(1)

from reportlab.lib.pagesizes import letter
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image, Table, TableStyle, PageBreak
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib import colors
from reportlab.lib.units import inch

# -------------------------------------------------------------
# 1. INITIALIZE AI MODELS
# -------------------------------------------------------------
print("-> Initializing Zero-Shot NLP Classifier...")
nlp_classifier = pipeline("zero-shot-classification", model="facebook/bart-large-mnli", device=0 if torch.cuda.is_available() else -1)

print("-> Initializing EasyOCR Engine...")
# We only load English. gpu=True if possible
ocr_reader = easyocr.Reader(['en'], gpu=torch.cuda.is_available())

print("Models loaded successfully!\n")

# -------------------------------------------------------------
# 2. MEDICAL DATABASE & KEYWORDS
# -------------------------------------------------------------

DISEASES = ["Diabetes", "Heart Disease", "Hypertension", "Obesity", "Anemia", "Liver Disease", "Asthma"]

# Fuzzy keyword mappings to boost scores based on mentions in text
KEYWORDS = {
    "Diabetes": ["sugar", "diabetes", "thirsty", "urination", "glucose", "insulin", "sweet", "fatigue", "vision"],
    "Heart Disease": ["heart", "chest pain", "breath", "dizzy", "palpitation", "nausea", "sweating", "cardiac"],
    "Hypertension": ["blood pressure", "headache", "vision", "nosebleed", "hypertension", "ringing", "tinnitus"],
    "Obesity": ["weight gain", "obese", "heavy", "bmi", "fat", "snoring", "joint pain"],
    "Anemia": ["iron", "weakness", "pale", "dizzy", "cold hands", "breath", "blood"],
    "Liver Disease": ["jaundice", "yellow", "liver", "abdomen pain", "nausea", "swelling", "vomiting", "alcohol"],
    "Asthma": ["wheezing", "breath", "coughing", "chest tightness", "asthma", "allergy", "inhaler"]
}

TREATMENT_DB = {
    "Diabetes": {
        "future_risks": ["Heart Disease (increase by 40%)", "Kidney Disease", "Neuropathy"],
        "medicines": "Metformin, Sulfonylureas (Glipizide), Insulin glargine",
        "diet": "Low carb, high fiber, whole grains. Avoid refined sugars.",
        "exercise": "30 mins moderate aerobic exercise daily (walking, swimming)."
    },
    "Heart Disease": {
        "future_risks": ["Heart Attack", "Stroke", "Heart Failure"],
        "medicines": "Aspirin, Statins (Atorvastatin), Beta-blockers (Metoprolol)",
        "diet": "Mediterranean diet. Low sodium, saturated fats, and trans fats.",
        "exercise": "Consult physician before starting. Gradual cardiovascular training."
    },
    "Hypertension": {
        "future_risks": ["Heart Disease (increase by 50%)", "Stroke", "Aneurysm"],
        "medicines": "ACE Inhibitors (Lisinopril), Calcium Channel Blockers (Amlodipine)",
        "diet": "DASH Diet. Less than 1,500 mg of sodium per day. High potassium.",
        "exercise": "Regular aerobic exercise like brisk walking for 150 mins/week."
    },
    "Obesity": {
        "future_risks": ["Diabetes (increase by 60%)", "Sleep Apnea", "Hypertension"],
        "medicines": "Orlistat, Liraglutide (Under medical supervision only)",
        "diet": "Caloric deficit. High protein, vegetables. Avoid processed foods.",
        "exercise": "Combination of resistance training and 200+ mins/week of cardio."
    },
    "Anemia": {
        "future_risks": ["Severe fatigue", "Heart complications (Arrhythmia)"],
        "medicines": "Ferrous Sulfate (Iron supplements), Vitamin B12, Folic acid",
        "diet": "Red meats, leafy greens (spinach), lentils, vitamin C to boost iron absorption.",
        "exercise": "Light to moderate walking. Avoid high-intensity workouts if very fatigued."
    },
    "Liver Disease": {
        "future_risks": ["Cirrhosis", "Liver Failure", "Portal Hypertension"],
        "medicines": "Ursodeoxycholic acid, Diuretics (Spironolactone for swelling)",
        "diet": "Low sodium. Strictly NO ALCOHOL. Adequate protein.",
        "exercise": "Moderate activity. Stop if severe fatigue occurs."
    },
    "Asthma": {
        "future_risks": ["Pneumonia", "Permanent lung damage"],
        "medicines": "Short-acting beta-agonists (Albuterol), Inhaled corticosteroids",
        "diet": "Rich in fruits/veg (antioxidants). Avoid allergy triggers.",
        "exercise": "Swimming is excellent. Warm up properly. Keep inhaler nearby."
    }
}

# -------------------------------------------------------------
# 3. TEXT PROCESSING & AI LOGIC
# -------------------------------------------------------------

def extract_text_from_image(image_path):
    """Uses EasyOCR to extract text from a medical document/prescription image."""
    try:
        results = ocr_reader.readtext(image_path)
        extracted = " ".join([res[1] for res in results])
        return extracted
    except Exception as e:
        print(f"Error reading image: {e}")
        return ""

def fuzzy_keyword_score(text, disease):
    """Calculates a fuzzy score based on keyword frequency."""
    text_lower = text.lower()
    score = 0.0
    for kw in KEYWORDS[disease]:
        count = text_lower.count(kw)
        if count > 0:
            score += 0.3 * count # Base weight per keyword
    return min(1.0, score) # Max cap at 1.0

def predict_diseases(medical_text):
    """Uses Zero-Shot NLP and Keyword Fuzzy Logic to predict disease probabilities."""
    print("-> AI is analyzing the medical history...")
    
    # 1. Zero-shot prediction over all diseases
    # Provide a context to the model to help zero-shot accuracy
    hypothesis_template = "This patient has symptoms of {}."
    nlp_results = nlp_classifier(medical_text, DISEASES, hypothesis_template=hypothesis_template, multi_label=True)
    
    predictions = {}
    for i, disease in enumerate(nlp_results['labels']):
        prob = nlp_results['scores'][i]
        
        # 2. Fuzzy Keyword Logic Extraction
        kw_score = fuzzy_keyword_score(medical_text, disease)
        
        # 3. Fuzzy Ensemble: Average the semantic NLP score and the hard keyword score
        # Give slightly more weight to semantic NLP
        ensemble_score = (prob * 0.7) + (kw_score * 0.3)
        ensemble_score = min(1.0, round(ensemble_score, 3))
        
        predictions[disease] = ensemble_score
        
    # Sort by probability descending
    predictions = dict(sorted(predictions.items(), key=lambda item: item[1], reverse=True))
    return predictions

# -------------------------------------------------------------
# 4. PLOTTING & PDF GENERATION
# -------------------------------------------------------------

def create_health_graph(predictions, patient_name):
    """Uses Matplotlib to generate a stylistic bar chart of probabilities."""
    diseases = list(predictions.keys())
    probs = list(predictions.values())
    
    colors = []
    for p in probs:
        if p < 0.4: colors.append('green')
        elif p < 0.7: colors.append('orange')
        else: colors.append('red')

    plt.figure(figsize=(8, 4))
    bars = plt.barh(diseases, [p*100 for p in probs], color=colors, edgecolor='black', alpha=0.7)
    plt.axvline(x=70, color='r', linestyle='--', label='High Risk Threshold')
    plt.axvline(x=40, color='y', linestyle='--', label='Moderate Risk Threshold')
    
    plt.xlabel('Probability (%)')
    plt.title(f'Diagnostic Risk Assessment for {patient_name}')
    plt.xlim(0, 100)
    plt.gca().invert_yaxis()  # Highest prob at top
    plt.legend()
    plt.tight_layout()
    
    filepath = f"temp_graph_{patient_name.replace(' ', '_')}.png"
    plt.savefig(filepath, dpi=300)
    plt.close()
    return filepath

def create_radar_chart(predictions, patient_name):
    """Generates a radar chart comparing patient data to normal baseline."""
    labels = list(predictions.keys())
    patient_values = [v * 100 for v in predictions.values()]
    normal_values = [15.0] * len(labels)  # Base 15% risk is normal
    
    # Close the polygon for radar chart
    labels.append(labels[0])
    patient_values.append(patient_values[0])
    normal_values.append(normal_values[0])
    
    angles = np.linspace(0, 2 * np.pi, len(labels) - 1, endpoint=False).tolist()
    angles.append(angles[0])
    
    fig, ax = plt.subplots(figsize=(6, 6), subplot_kw=dict(polar=True))
    
    ax.plot(angles, normal_values, color='green', linewidth=2, label='Normal Baseline')
    ax.fill(angles, normal_values, color='green', alpha=0.25)
    
    ax.plot(angles, patient_values, color='darkred', linewidth=2, label=f'{patient_name} Data')
    ax.fill(angles, patient_values, color='red', alpha=0.4)
    
    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)
    
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(labels[:-1], fontsize=9)
    
    ax.set_ylim(0, 100)
    plt.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1))
    plt.title(f"Health Radar Chart (Normal vs Patient)", y=1.08, fontweight='bold')
    
    filepath = f"temp_radar_{patient_name.replace(' ', '_')}.png"
    plt.tight_layout()
    plt.savefig(filepath, dpi=300, bbox_inches='tight')
    plt.close()
    return filepath

def generate_pdf(patient_name, input_text, predictions, graph_path, radar_path):
    """Uses ReportLab to generate a beautifully styled PDF."""
    pdf_filename = f"Patient_Prescription_{patient_name.replace(' ', '_')}.pdf"
    doc = SimpleDocTemplate(pdf_filename, pagesize=letter)
    
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle('Title', parent=styles['Heading1'], alignment=1, textColor=colors.HexColor("#1b4b82"), spaceAfter=14)
    heading2 = ParagraphStyle('H2', parent=styles['Heading2'], textColor=colors.HexColor("#26619c"), spaceAfter=10)
    normal_style = styles['Normal']
    alert_style = ParagraphStyle('Alert', parent=styles['Normal'], textColor=colors.red, spaceAfter=10)
    
    elements = []
    
    # Header
    elements.append(Paragraph("<b>MedAI NLP Diagnostic Prescription</b>", title_style))
    elements.append(Paragraph(f"<b>Patient Name:</b> {patient_name} &nbsp;&nbsp;&nbsp; <b>Date:</b> {datetime.date.today().strftime('%B %d, %Y')}", normal_style))
    elements.append(Spacer(1, 12))
    
    # Input Summary
    elements.append(Paragraph("<b><u>Provided Medical History / Symptoms:</u></b>", heading2))
    elements.append(Paragraph(f"<i>\"{input_text}\"</i>", normal_style))
    elements.append(Spacer(1, 12))
    
    # AI Assessment
    elements.append(Paragraph("<b><u>AI Risk Probability Assessment:</u></b>", heading2))
    elements.append(Image(graph_path, width=6.5*inch, height=3.25*inch))
    elements.append(Spacer(1, 10))
    # Radar Graph Output showing normal vs patient comparison
    elements.append(Image(radar_path, width=4.5*inch, height=4.5*inch))
    elements.append(Spacer(1, 12))
    
    # Find active diseases (Prob > 0.4)
    active_diseases = {k: v for k, v in predictions.items() if v > 0.4}
    
    if not active_diseases:
        elements.append(Paragraph("<b>Great news!</b> The AI did not detect a high likelihood of any tracked major diseases based on your input. Maintain a healthy lifestyle.", normal_style))
    else:
        for disease, prob in active_diseases.items():
            if prob >= 0.7:
                risk_level = "<font color='red'><b>HIGH RISK</b></font>"
            else:
                risk_level = "<font color='orange'><b>MODERATE RISK</b></font>"
                
            db_info = TREATMENT_DB[disease]
            
            elements.append(Paragraph(f"<b>► {disease}</b> - {risk_level} ({prob*100:.1f}%)", styles['Heading3']))
            
            # Sub-table for treatment info
            data = [
                ["💊 Suggested Active Ingredients:", db_info["medicines"]],
                ["🍎 Diet Plan:", db_info["diet"]],
                ["🏃 Exercise Routine:", db_info["exercise"]],
                ["⚠ Associated Future Risks:", ", ".join(db_info["future_risks"])]
            ]
            t = Table(data, colWidths=[2*inch, 4.5*inch])
            t.setStyle(TableStyle([
                ('ALIGN', (0,0), (-1,-1), 'LEFT'),
                ('VALIGN', (0,0), (-1,-1), 'TOP'),
                ('TEXTCOLOR', (0,0), (0,-1), colors.HexColor("#1b4b82")),
                ('FONTNAME', (0,0), (0,-1), 'Helvetica-Bold'),
                ('BOTTOMPADDING', (0,0), (-1,-1), 8),
            ]))
            elements.append(t)
            elements.append(Spacer(1, 10))

    elements.append(Spacer(1, 20))
    
    # Disclaimer
    disclaimer = "<b>🚨 MEDICAL DISCLAIMER 🚨</b><br/>This document is automatically generated by an artificial intelligence model using fuzzy logic and zero-shot NLP classification. It is for informational and educational purposes ONLY. This is NOT a real medical diagnosis, and the listed medicines are simply chemical formulas suggested by statistical distributions. You MUST consult a licensed physician before starting any medical treatment, diet, or exercise regime."
    elements.append(Paragraph(disclaimer, alert_style))
    
    doc.build(elements)
    print(f"\n✅ Successfully generated PDF: {pdf_filename}")
    
    # Clean up temp graph image
    try:
        os.remove(graph_path)
        os.remove(radar_path)
    except:
        pass


# -------------------------------------------------------------
# MAIN EXECUTION
# -------------------------------------------------------------
if __name__ == "__main__":
    print("\n" + "="*50)
    print(" 🏥 MED-AI NLP MEDICAL HISTORY ANALYZER 🏥 ")
    print("="*50)
    
    patient_name = input("\nEnter Patient Name: ").strip()
    if not patient_name: patient_name = "Anonymous Patient"
    
    print("\nHow would you like to provide your medical history?")
    print("1. Type it interactively")
    print("2. Upload an image (prescription/document) for OCR")
    print("3. Both")
    
    choice = input("Select option (1/2/3): ").strip()
    
    final_text = ""
    
    if choice in ['2', '3']:
        image_path = input("Enter the absolute path to the image file: ").strip()
        print("\n⏳ Running OCR to extract text from the image...")
        extracted = extract_text_from_image(image_path)
        if extracted:
            print(f"-- Extracted from image: \"{extracted}\"")
            final_text += extracted + ". "
        else:
            print("-- No text extracted from image or file not found.")
            
    if choice in ['1', '3']:
        print("\nPlease type your medical history, symptoms, and feelings below.")
        user_text = input("> ")
        final_text += user_text
        
    final_text = final_text.strip()
    
    if not final_text:
        print("\n❌ No text provided. Exiting.")
        exit(0)
        
    print(f"\n--- Final Text for Analysis ---\n{final_text}\n-------------------------------")
    
    predictions = predict_diseases(final_text)
    
    print("\n🩺 Predicted Disease Probabilities:")
    for d, p in predictions.items():
        print(f" - {d}: {p*100:.1f}%")
        
    graph_path = create_health_graph(predictions, patient_name)
    radar_path = create_radar_chart(predictions, patient_name)
    generate_pdf(patient_name, final_text, predictions, graph_path, radar_path)
    print("="*50)
