from flask import Flask, render_template, request
from rag import answer_question

app = Flask(__name__)

@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "POST":
        # TODO: Get query from form and get answer
        query = request.form.get("query")
        answer = answer_question(query)
        
        return render_template("index.html", answer=answer)
    else:
        return render_template("index.html")

if __name__ == "__main__":
    app.run(debug=True)
