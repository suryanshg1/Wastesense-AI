
# TACO Class ID to Name Mapping based on standard TACO dataset
TACO_CLASSES = {
    0: 'Aluminium foil', 1: 'Battery', 2: 'Aluminium blister pack', 3: 'Carded blister pack', 
    4: 'Other plastic bottle', 5: 'Clear plastic bottle', 6: 'Glass bottle', 7: 'Plastic bottle cap', 
    8: 'Metal bottle cap', 9: 'Broken glass', 10: 'Food Can', 11: 'Aerosol', 12: 'Drink can', 
    13: 'Toilet tube', 14: 'Other carton', 15: 'Egg carton', 16: 'Drink carton', 17: 'Corrugated carton', 
    18: 'Meal carton', 19: 'Pizza box', 20: 'Paper cup', 21: 'Disposable plastic cup', 22: 'Foam cup', 
    23: 'Glass cup', 24: 'Other plastic cup', 25: 'Food waste', 26: 'Glass jar', 27: 'Plastic lid', 
    28: 'Metal lid', 29: 'Other plastic', 30: 'Magazine paper', 31: 'Tissues', 32: 'Wrapping paper', 
    33: 'Normal paper', 34: 'Paper bag', 35: 'Plastified paper bag', 36: 'Plastic film', 37: 'Six pack rings', 
    38: 'Garbage bag', 39: 'Other plastic wrapper', 40: 'Single-use carrier bag', 41: 'Polypropylene bag', 
    42: 'Crisp packet', 43: 'Spread tub', 44: 'Tupperware', 45: 'Disposable food container', 
    46: 'Foam food container', 47: 'Other plastic container', 48: 'Plastic glooves', 49: 'Plastic utensils', 
    50: 'Pop tab', 51: 'Rope & strings', 52: 'Scrap metal', 53: 'Shoe', 54: 'Squeezable tube', 
    55: 'Plastic straw', 56: 'Paper straw', 57: 'Styrofoam piece', 58: 'Unlabeled litter', 59: 'Cigarette'
}

# Mapping to WasteSense 6 Classes
# glass, paper, cardboard, plastic, metal, trash
WASTE_MAPPING = {
    'Aluminium foil': 'metal',
    'Battery': 'battery',
    'Aluminium blister pack': 'metal',
    'Carded blister pack': 'plastic',
    'Other plastic bottle': 'plastic',
    'Clear plastic bottle': 'plastic',
    'Glass bottle': 'glass',
    'Plastic bottle cap': 'plastic',
    'Metal bottle cap': 'metal',
    'Broken glass': 'glass',
    'Food Can': 'metal',
    'Aerosol': 'metal',
    'Drink can': 'metal',
    'Toilet tube': 'cardboard',
    'Other carton': 'cardboard',
    'Egg carton': 'cardboard',
    'Drink carton': 'cardboard',
    'Corrugated carton': 'cardboard',
    'Meal carton': 'cardboard',
    'Pizza box': 'cardboard',
    'Paper cup': 'paper',
    'Disposable plastic cup': 'plastic',
    'Foam cup': 'plastic',
    'Glass cup': 'glass',
    'Other plastic cup': 'plastic',
    'Food waste': 'organic',
    'Glass jar': 'glass',
    'Plastic lid': 'plastic',
    'Metal lid': 'metal',
    'Other plastic': 'plastic',
    'Magazine paper': 'paper',
    'Tissues': 'paper',
    'Wrapping paper': 'paper',
    'Normal paper': 'paper',
    'Paper bag': 'paper',
    'Plastified paper bag': 'paper',
    'Plastic film': 'plastic',
    'Six pack rings': 'plastic',
    'Garbage bag': 'plastic',
    'Other plastic wrapper': 'plastic',
    'Single-use carrier bag': 'plastic',
    'Polypropylene bag': 'plastic',
    'Crisp packet': 'plastic',
    'Spread tub': 'plastic',
    'Tupperware': 'plastic',
    'Disposable food container': 'plastic',
    'Foam food container': 'plastic',
    'Other plastic container': 'plastic',
    'Plastic glooves': 'plastic',
    'Plastic utensils': 'plastic',
    'Pop tab': 'metal',
    'Rope & strings': 'trash',
    'Scrap metal': 'metal',
    'Shoe': 'shoes',
    'Squeezable tube': 'plastic',
    'Plastic straw': 'plastic',
    'Paper straw': 'paper',
    'Styrofoam piece': 'plastic',
    'Unlabeled litter': 'trash',
    'Cigarette': 'trash'
}

def get_supercategory(cat_id):
    if cat_id not in TACO_CLASSES:
        return "trash"
    name = TACO_CLASSES[cat_id]
    return WASTE_MAPPING.get(name, "trash")
