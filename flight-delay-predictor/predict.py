import joblib
import sys
clf = joblib.load('model.joblib')
# usage: python predict.py hour wind prev
if len(sys.argv)<4:
    print('Usage: python predict.py hour wind prev'); raise SystemExit
hour=float(sys.argv[1]); wind=float(sys.argv[2]); prev=float(sys.argv[3])
print('Delay probability (pred):', clf.predict([[hour,wind,prev]])[0])