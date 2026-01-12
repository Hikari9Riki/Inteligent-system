from flask import Flask, render_template, request
from model_logic import run_analysis
import inspect
import model_logic # Importing module to read source code

app = Flask(__name__)

@app.route('/', methods=['GET', 'POST'])
def index():
    results = None
    dataset = 'iris' # Default
    
    # Get the raw code to display on the website
    source_code = inspect.getsource(model_logic)

    if request.method == 'POST':
        dataset = request.form.get('dataset')
        # Run the logic and get results/images
        results = run_analysis(dataset)

    return render_template('index.html', results=results, source_code=source_code, dataset=dataset)

if __name__ == '__main__':
    app.run(debug=True)