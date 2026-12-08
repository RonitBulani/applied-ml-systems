NYC 311 Development Inference Add-on

Copy predict_nyc311.py beside the project scripts.
Copy example_request.json into the project root.
Copy tests/test_predict_nyc311.py into the existing tests folder.

Run from project root:
python -m unittest discover -s tests -v
python predict_nyc311.py --model-dir local_data/nyc311_dev_model_v1 --input example_request.json

Input has complaint_type, borough, channel, and created_date (NYC local naive timestamp).
hour/weekday/month are derived; weekdays are Monday=0 ... Sunday=6.
The model was trained on the HISTORICAL COMPLETED-CASE subset. Output is a demonstration,
not an established probability for every newly submitted 311 request.
Only load joblib artifacts you trust; a checksum is not a security signature.

Compatibility: uploaded model was serialized with scikit-learn 1.7.2.
If your local environment differs, use Python -m pip install scikit-learn==1.7.2
in your project virtual environment (do not change other environments).
