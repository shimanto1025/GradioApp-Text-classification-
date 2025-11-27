import gradio as gr
from transformers import pipeline

def classify_text(text):
    if not text.strip():
        return "Please enter some text to classify"
    
    try:
        classifier = pipeline("sentiment-analysis", model="distilbert-base-uncased-finetuned-sst-2-english")
        
        result = classifier(text)[0]
        
        label = result['label']
        score = result['score']
        
        if label == "POSITIVE":
            emoji = "😊"
            color = "positive"
        else:
            emoji = "😞" 
            color = "negative"
            
        return f"{emoji} **{label}**\n\nConfidence: **{score:.2%}**"
        
    except Exception as e:
        return f" Error: {str(e)}"


demo = gr.Interface(
    fn=classify_text,
    inputs=gr.Textbox(
        lines=4, 
        placeholder="Type your text here and I'll analyze the sentiment...\n\nTry: 'I love this!' or 'This is terrible.'",
        label="📝 Your Text",
        show_copy_button=True
    ),
    outputs=gr.Textbox(
        label="🎯 Analysis Result",
        show_copy_button=True
    ),
    title="Sentiment Analyzer",
    description="Discover the emotional tone of your text! This AI model quickly determines if your writing is positive or negative.",
    
    examples=[
        ["I'm very happy to be here!"],
        ["This is the worst experience I've ever had."],
        ["Why is this so difficult."],
        ["I can't believe how wonderful this day has been!"],
        ["This movie is boring and poorly made."]
    ],
    theme="soft",
    allow_flagging="never",
    css="""
    .gradio-container {
        max-width: 800px !important;
    }
    """
)

if __name__ == "__main__":
    print("Launching Enhanced Sentiment Analyzer...")
    print("Opening at: http://127.0.0.1:7860")
    demo.launch(
        server_name="127.0.0.1", 
        server_port=7860, 
        share=False,
        inbrowser=True 
    )