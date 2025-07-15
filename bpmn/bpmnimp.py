import os
from transformers import AutoModelForTokenClassification, AutoTokenizer, pipeline
import networkx as nx
import matplotlib.pyplot as plt

FILE_NAME = "iso_process.txt"

if not os.path.exists(FILE_NAME):
    with open(FILE_NAME, "w", encoding="utf-8") as f:
        f.write(
            "Start Event: Purchase Request Submitted.\n"
            "Task: Employee fills out the purchase request form.\n"
            "Task: Manager reviews the purchase request.\n"
            "Gateway: Request Approved?\n"
            "Task: Purchasing department creates a purchase order.\n"
            "Task: Supplier receives the purchase order.\n"
            "Task: Supplier delivers the goods.\n"
            "Task: Warehouse checks and stores the goods.\n"
            "Task: Finance department processes the invoice.\n"
            "End Event: Payment completed."
        )

with open(FILE_NAME, "r", encoding="utf-8") as f:
    text = f.read()

# Load model and tokenizer
model_name = "jtlicardo/bpmn-information-extraction-v2"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForTokenClassification.from_pretrained(model_name)
bpmn_pipe = pipeline("ner", model=model, tokenizer=tokenizer, aggregation_strategy="simple")

# The model likes one step per line, so split lines and aggregate results
results = []
for line in text.split('\n'):
    if line.strip():
        results.extend(bpmn_pipe(line.strip()))

# Print raw results for debug
print("Raw Model Output:")
for res in results:
    print(res)

# Extract BPMN elements by correct labels
agents = [item['word'] for item in results if item['entity_group'] == "AGENT"]
tasks  = [item['word'] for item in results if item['entity_group'] == "TASK"]
infos  = [item['word'] for item in results if item['entity_group'] == "PROCESS_INFO"]

# For fun: pair up AGENT/TASK if they're close in a sentence
pairs = []
current_agent = None
current_task = None
for res in results:
    if res['entity_group'] == "AGENT":
        current_agent = res['word']
    elif res['entity_group'] == "TASK":
        current_task = res['word']
    if current_agent and current_task:
        pairs.append((current_agent, "performs", current_task))
        current_agent = None
        current_task = None

# Add process start/end if found
if len(infos) >= 2:
    pairs = [(infos[0], "starts_with", tasks[0])] + pairs + [(tasks[-1], "ends_with", infos[-1])]

print("\nAgents:", agents)
print("Tasks:", tasks)
print("Process Infos:", infos)
print("Agent-Task Pairs:", pairs)

# Build and plot the graph
G = nx.DiGraph()
for agent, rel, task in pairs:
    G.add_node(agent, type="AGENT")
    G.add_node(task, type="TASK")
    G.add_edge(agent, task, label=rel)

color_map = []
for node, data in G.nodes(data=True):
    if data['type'] == "AGENT":
        color_map.append("violet")
    elif data['type'] == "TASK":
        color_map.append("orange")
    else:
        color_map.append("gray")

pos = nx.spring_layout(G, k=0.6, iterations=50)
nx.draw(G, pos, with_labels=True, node_color=color_map, node_size=1800, font_size=10)
edge_labels = nx.get_edge_attributes(G, 'label')
if edge_labels:
    nx.draw_networkx_edge_labels(G, pos, edge_labels=edge_labels, font_color='green')
plt.title("BPMN Info Extraction (AGENT-TASK Graph)")
plt.tight_layout()
plt.show()
