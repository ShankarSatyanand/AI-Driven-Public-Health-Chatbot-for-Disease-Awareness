import json
import firebase_admin
from firebase_admin import credentials, firestore

def upload_data_to_firestore(json_file_path, service_account_key_path):
    try:
        if not firebase_admin._apps:
            cred = credentials.Certificate(service_account_key_path)
            firebase_admin.initialize_app(cred)
        db = firestore.client()
        print("Successfully connected to Firestore.")

        with open(json_file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        print(f"Loaded data from {json_file_path}.")

        for collection_name, documents in data.items():
            print(f"\nProcessing collection: '{collection_name}'...")
            for doc_id, doc_data in documents.items():
                try:
                    doc_ref = db.collection(collection_name).document(doc_id)
                    doc_ref.set(doc_data)
                    print(f"  - Successfully uploaded document: '{doc_id}'")
                except Exception as e:
                    print(f"  - Error uploading document '{doc_id}': {e}")
        
        print("\nData upload complete!")
    except FileNotFoundError:
        print(f"Error: The file was not found at the specified path: {json_file_path} or {service_account_key_path}")
    except Exception as e:
        print(f"An unexpected error occurred: {e}")

if __name__ == "__main__":
    json_file = "data.json"
    service_key = "serviceAccountKey.json"
    upload_data_to_firestore(json_file, service_key)