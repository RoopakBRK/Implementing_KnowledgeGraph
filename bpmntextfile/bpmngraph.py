import os
from transformers import AutoModelForTokenClassification, AutoTokenizer, pipeline
import networkx as nx
import matplotlib.pyplot as plt

FILE_NAME = "big_sample.txt"

# Read your text data
if not os.path.exists(FILE_NAME):
    with open(FILE_NAME, "w", encoding="utf-8") as f:
        f.write(
            "Alice lives in Delhi. Bob loves Alice. Bob works at Acme Corp. Acme Corp is located in Delhi.\n"
            "Charlie is friends with Bob. Charlie studies at Delhi University. Delhi University is in Delhi.\n"
            "Eve knows Alice. Eve works at DataWorks. DataWorks has offices in Mumbai and Delhi.\n"
            "Frank is the CEO of Acme Corp. Frank moved to Mumbai. Alice visited Mumbai last year.\n"
            "Grace joined DataWorks in 2020. Grace graduated from Delhi University.\n"
            "Heidi lives in Bangalore. Heidi is a manager at Acme Corp. Ivan moved to Bangalore in 2022.\n"
            "Judy is friends with Grace and Ivan. Judy works remotely for DataWorks from Kolkata.\n"
            "Kolkata is in India. Mumbai is in India. Delhi is in India. Bangalore is in India.\n"
            "Acme Corp acquired DataWorks in 2023.\n"
        )

with open(FILE_NAME, "r", encoding="utf-8") as f:
    text = f.read()

# Load the BPMN extraction model and pipeline
model_name = "jtlicardo/bpmn-information-extraction-v2"
print("Loading BPMN extraction model (first time may take a minute)...")
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForTokenClassification.from_pretrained(model_name)
bpmn_pipe = pipeline("ner", model=model, tokenizer=tokenizer, aggregation_strategy="simple")

# Run model and print results for debugging
print("\n--- Model Output ---")
bpmn_results = bpmn_pipe(text)
for res in bpmn_results:
    print(res)

# Organize elements
activities = [item['word'] for item in bpmn_results if item['entity_group'] == "Activity"]
events     = [item['word'] for item in bpmn_results if item['entity_group'] == "Event"]
gateways   = [item['word'] for item in bpmn_results if item['entity_group'] == "Gateway"]
actors     = [item['word'] for item in bpmn_results if item['entity_group'] == "Actor"]

# If the model finds nothing, fallback to pattern-based extraction!
if not (activities or events or gateways or actors):
    print("\nModel found no BPMN elements! Using pattern-based fallback extraction.")
    import re
    activity_pattern = re.compile(r"([A-Z][a-z]+) ([a-z]+) ([A-Z][a-zA-Z0-9 ]+)")
    activities = []
    for match in activity_pattern.finditer(text):
        actor, action, target = match.groups()
        activity = f"{actor} {action} {target}"
        activities.append(activity)
    # Just for demo: no events/gateways/actors in fallback

# Remove duplicates, preserve order
def dedupe(lst):
    seen = set()
    res = []
    for x in lst:
        if x not in seen:
            seen.add(x)
            res.append(x)
    return res

activities = dedupe(activities)
events = dedupe(events)
gateways = dedupe(gateways)
actors = dedupe(actors)

# --- GRAPH CONSTRUCTION ---
G = nx.DiGraph()

for node in activities:
    G.add_node(node, type="Activity")
for node in events:
    G.add_node(node, type="Event")
for node in gateways:
    G.add_node(node, type="Gateway")
for node in actors:
    G.add_node(node, type="Actor")

# If we have multiple activities, chain them for a simple sequence flow
if len(activities) > 1:
    for i in range(len(activities) - 1):
        G.add_edge(activities[i], activities[i+1], label="sequenceFlow")

# Link actors to activities if both exist
for actor in actors:
    for activity in activities:
        if actor.split()[0] in activity:  # simple heuristic
            G.add_edge(actor, activity, label="performs")

# If nothing, add a dummy node to show something!
if G.number_of_nodes() == 0:
    G.add_node("No BPMN Elements Found", type="Dummy")

# Color by BPMN type
type2color = {
    "Activity": "orange",
    "Event": "lightgreen",
    "Gateway": "skyblue",
    "Actor": "violet",
    "Dummy": "grey"
}
color_map = []
for n in G.nodes(data=True):
    color_map.append(type2color.get(n[1].get('type', 'Dummy'), "grey"))

pos = nx.spring_layout(G, k=0.6, iterations=50)
nx.draw(G, pos, with_labels=True, node_color=color_map, node_size=1600, font_size=9)
edge_labels = nx.get_edge_attributes(G, 'label')
if edge_labels:
    nx.draw_networkx_edge_labels(G, pos, edge_labels=edge_labels, font_color='green')
plt.title("BPMN Information Extraction Graph")
plt.tight_layout()
plt.show()

# Print elements found
print("\nFinal Extracted:")
print("Activities:", activities)
print("Events:", events)
print("Gateways:", gateways)
print("Actors:", actors)
