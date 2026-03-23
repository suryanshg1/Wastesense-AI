class MaterialReasoner:
    """
    Combines Vision (Class) and Reading (OCR) to infer material properties.
    """
    def __init__(self):
        pass

    def infer_material(self, predicted_class, ocr_keywords):
        """
        Input: predicted_class (str), ocr_keywords (list)
        Output: dict {material, type, bio_degradable}
        """
        predicted_class = predicted_class.lower()
        attributes = {
            "material": predicted_class,
            "type": predicted_class.title(), # Default to material name instead of "Unknown"
            "bio_degradable": False
        }

        # Material Logic
        if predicted_class == "plastic":
            if "PET" in ocr_keywords:
                attributes["type"] = "PET (Type 1)"
            elif "HDPE" in ocr_keywords:
                attributes["type"] = "HDPE (Type 2)"
            elif "PVC" in ocr_keywords:
                attributes["type"] = "PVC (Type 3)"
            else:
                 attributes["type"] = "Generic Plastic" # Optimization: Default type
        
        # Bio Logic
        if "COMPOST" in ocr_keywords or "BIO" in ocr_keywords:
            attributes["bio_degradable"] = True
            
        return attributes

class DisposalReasoner:
    """
    Determines the correct disposal action based on material attributes.
    """
    def __init__(self):
        pass

    def determine_disposal(self, attributes, confidence):
        """
        Input: attributes (dict), confidence (float)
        Output: dict {action, category, reason}
        """
        action = "Check Local Guidelines"
        category = "Uncertain"
        reason = "Confidence too low or ambiguous material."

        material = attributes.get("material", "trash")
        mat_type = attributes.get("type", "Unknown")
        is_bio = attributes.get("bio_degradable", False)

        # 1. Confidence Check (Lowered to 0.40 for better usability)
        # If low but material is detected, we try to give a hint
        if confidence < 0.40:
             return {
                "action": "Manual Check Required",
                "category": "Uncertain",
                "reason": f"Model confidence ({confidence:.2f}) is too low."
            }
        
        # 2. Heuristic Logic
        
        # Cardboard / Paper
        if material in ["cardboard", "paper"]:
            action = "Recycle (Blue Bin)"
            category = "Dry Waste"
            reason = f"{material.title()} is recyclable. Ensure it is clean."
            if is_bio or "pizza" in material: # Heuristic for pizza boxes
                 action = "Compost (if soiled) or Recycle"
                 reason = "Soiled cardboard belongs in compost."

        # Glass / Metal
        elif material in ["glass", "metal"]:
            action = "Recycle (Rinse)"
            category = "Dry Waste"
            reason = f"{material.title()} is infinitely recyclable."

        # Plastic
        elif material == "plastic":
            # If we know the type from OCR
            if "Type" in mat_type:
                action = "Recycle"
                category = "Dry Waste"
                reason = f"Identified {mat_type} plastic."
            else:
                # Default for generic plastic if confidence is decent
                action = "Recycle (Check Number)"
                category = "Dry Waste"
                reason = "Most rigid plastics are recyclable. Check for triangle code."

        # Trash / Unknown
        elif material == "trash":
             action = "Landfill / General Waste"
             category = "General Waste"
             reason = "Identified as general non-recyclable waste."

        # Organic / Food
        elif material == "organic":
             action = "Compost / Organic Bin"
             category = "Wet Waste"
             reason = "Biodegradable organic matter. Use compost bin if available."

        # Battery
        elif material == "battery":
             action = "Hazardous Waste / E-Waste"
             category = "Hazardous"
             reason = "Do NOT bin. Take to designated battery recycling point."

        # Clothes / Shoes
        elif material in ["clothes", "shoes"]:
             action = "Donate / Textile Recycling"
             category = "Dry Waste"
             reason = "Clean items can be donated. Worn items go to textile recycling."

        return {
            "action": action,
            "category": category,
            "reason": reason
        }
