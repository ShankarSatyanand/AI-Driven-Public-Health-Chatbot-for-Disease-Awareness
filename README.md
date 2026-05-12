# AI-Driven Public Health Chatbot for Disease Awareness

## Overview

This project is an AI-powered public health chatbot designed to provide disease awareness, symptom-related guidance, and health information using Natural Language Processing (NLP) and Machine Learning techniques.

The chatbot is trained on healthcare-related intents and responses and can assist users with:

* Disease awareness
* Symptom understanding
* Preventive healthcare guidance
* Basic health-related queries

---

# Tech Stack

* Python
* Transformers / NLP
* Machine Learning
* Firebase / Firestore
* CSV & JSON datasets

---

# Project Structure

```bash
AI-Driven-Public-Health-Chatbot-for-Disease-Awareness/
│
├── health_chatbot_model/
├── main.py
├── train.py
├── upload_firestore.py
├── calendar_util.py
├── data.json
├── health_chatbot_intents.csv
├── requirements.txt
├── .gitignore
└── README.md
```

---

# Features

* AI-based healthcare chatbot
* NLP intent recognition
* Disease awareness responses
* Firestore database integration
* Custom healthcare dataset training
* Modular Python implementation

---

# Installation

## Clone the Repository

```bash
git clone https://github.com/ShankarSatyanand/AI-Driven-Public-Health-Chatbot-for-Disease-Awareness.git
cd AI-Driven-Public-Health-Chatbot-for-Disease-Awareness
```

## Install Dependencies

```bash
pip install -r requirements.txt
```

---

# Running the Project

```bash
python main.py
```

---

# Model Information

Large checkpoint/model files are excluded from this repository to reduce repository size.

Excluded files include:

* Model checkpoints
* Optimizer files
* Firebase service credentials

This is standard practice for production and public GitHub repositories.

---

# Security Note

Firebase service account credentials are intentionally excluded for security reasons.

If you want to use Firebase integration:

1. Create your own Firebase project
2. Generate a service account key
3. Place the JSON key file locally
4. Update the configuration paths accordingly

---

# Future Enhancements

* Web interface integration
* Voice-based chatbot support
* Multi-language support
* Advanced healthcare recommendation system
* Real-time disease information updates

---

# Author

Shankar Satyanand Matlapudi

B.Tech Information Technology
