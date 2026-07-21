import logging
import os
from flask import Flask, render_template, request, jsonify
from flask_cors import CORS
import worker  # Import the worker module

# Initialize Flask app and CORS
app = Flask(__name__)
cors = CORS(app, resources={r"/*": {"origins": "*"}})
app.logger.setLevel(logging.ERROR)

# Folder to store uploaded documents
UPLOAD_FOLDER = os.path.join(os.getcwd(), "uploads")
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Define the route for the index page
@app.route('/', methods=['GET'])
def index():
    return render_template('index.html')  # Render the index.html template

# Define the route for processing messages
@app.route('/process-message', methods=['POST'])
def process_message_route():
    user_message = request.json.get('userMessage')

    if not user_message:
        return jsonify({
            "botResponse": "I didn't receive a message. Please type something and try again."
        }), 400

    if worker.conversation_retrieval_chain is None:
        return jsonify({
            "botResponse": "Please upload a PDF document first before asking questions."
        }), 400

    print('user_message', user_message)

    try:
        bot_response = worker.process_prompt(user_message)
    except Exception as e:
        app.logger.error(f"Error processing prompt: {e}")
        return jsonify({
            "botResponse": "Something went wrong while processing your question. Please try again."
        }), 500

    return jsonify({
        "botResponse": bot_response
    }), 200

# Define the route for processing documents
@app.route('/process-document', methods=['POST'])
def process_document_route():
    # Check if a file was uploaded
    if 'file' not in request.files:
        return jsonify({
            "botResponse": "It seems like the file was not uploaded correctly, can you try "
                           "again. If the problem persists, try using a different file"
        }), 400

    file = request.files['file']

    if file.filename == '':
        return jsonify({
            "botResponse": "No file selected. Please choose a PDF and try again."
        }), 400

    if not file.filename.lower().endswith('.pdf'):
        return jsonify({
            "botResponse": "Only PDF files are supported right now. Please upload a .pdf file."
        }), 400

    # Save safely inside the uploads folder, using only the base filename
    safe_filename = os.path.basename(file.filename)
    file_path = os.path.join(UPLOAD_FOLDER, safe_filename)
    file.save(file_path)

    try:
        worker.process_document(file_path)
    except Exception as e:
        app.logger.error(f"Error processing document: {e}")
        return jsonify({
            "botResponse": "I couldn't process that PDF. Please check the file and try again."
        }), 500

    return jsonify({
        "botResponse": "Thank you for providing your PDF document. I have analyzed it, so now you can ask me any "
                       "questions regarding it!"
    }), 200

# Run the Flask app
if __name__ == "__main__":
    app.run(debug=True, port=8000, host='0.0.0.0')