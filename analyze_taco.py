import json
import collections

# Load Annotations
with open('TACO/data/annotations.json', 'r') as f:
    data = json.load(f)

# Count Classes
cats = {cat['id']: cat['name'] for cat in data['categories']}
cat_counts = collections.defaultdict(int)

for ann in data['annotations']:
    cat_counts[ann['category_id']] += 1

print("TACO Category Distribution:")
print(f"{'ID':<5} {'Name':<30} {'Count':<5}")
print("-" * 45)

sorted_cats = sorted(cat_counts.items(), key=lambda x: x[1], reverse=True)
for cat_id, count in sorted_cats:
    print(f"{cat_id:<5} {cats[cat_id]:<30} {count:<5}")
