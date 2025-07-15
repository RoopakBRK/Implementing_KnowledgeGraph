import spacy
import networkx as nx
import matplotlib.pyplot as plt

# Step 1: Read the text file
with open('sample.txt', 'r', encoding='utf-8') as f:
    text = f.read()

# Step 2: Load spaCy model
nlp = spacy.load("en_core_web_sm")
doc = nlp(text)

# Step 3: Function to extract subject-verb-object triples
def get_svo(sent):
    svos = []
    for token in sent:
        if token.dep_ == "ROOT":
            subj = [w for w in token.lefts if w.dep_ in ("nsubj", "nsubjpass")]
            obj = [w for w in token.rights if w.dep_ in ("dobj", "attr", "prep", "pobj")]
            if subj and obj:
                svos.append((subj[0].text, token.lemma_, obj[0].text))
    return svos

# Step 4: Extract triples from each sentence
triples = []
for sent in doc.sents:
    triples.extend(get_svo(sent))

print("Extracted Triples:")
for triple in triples:
    print(triple)

# Step 5: Build the knowledge graph
G = nx.DiGraph()
for head, rel, tail in triples:
    G.add_edge(head, tail, label=rel)

# Step 6: Visualize the graph
pos = nx.spring_layout(G)
nx.draw(G, pos, with_labels=True, node_color='lightblue', node_size=2000)
edge_labels = nx.get_edge_attributes(G, 'label')
nx.draw_networkx_edge_labels(G, pos, edge_labels=edge_labels)
plt.title("Knowledge Graph Visualization")
plt.show()
