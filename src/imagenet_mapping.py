
# Common ImageNet classes relevant to waste
IMAGENET_TO_WASTE = {
    # Plastic
    737: 'plastic', # pop_bottle
    898: 'plastic', # water_bottle
    720: 'plastic', # pill_bottle
    585: 'plastic', # hair_spray
    616: 'plastic', # knot (often confused)
    675: 'plastic', # moving_van (errors)
    
    # Paper/Cardboard
    479: 'cardboard', # carton
    998: 'paper', # ear
    694: 'paper', # pad
    535: 'paper', # envelope
    
    # Glass
    440: 'glass', # beer_bottle (Crucial!)
    441: 'glass', # beer_glass
    907: 'glass', # wine_bottle
    
    # Metal
    412: 'metal', # ashcan
    532: 'metal', # dome

    # Food / Organic (Apple, Banana, etc.) -> Trash (Bio)
    948: 'organic', # Granny_Smith
    949: 'organic', # strawberry
    950: 'organic', # orange
    951: 'organic', # lemon
    952: 'organic', # fig
    953: 'organic', # pineapple
    954: 'organic', # banana
    955: 'organic', # jackfruit
    956: 'organic', # custard_apple
    957: 'organic', # pomegranate
    988: 'organic', # acorn
    933: 'organic', # cheeseburger
    963: 'organic', # pizza
    923: 'organic', # plate (often with food)
    928: 'organic', # ice cream (The Apple Core!)
    965: 'organic', # burrito
    962: 'organic', # meatloaf
    924: 'organic', # guacamole
    
    # Common nature/outdoor confusion
    
    # Common nature/outdoor confusion
    981: 'trash', # ballplayer (confused with person holding trash)
    983: 'trash', # scuba_diver
    975: 'trash', # lakeside
    978: 'trash', # seashore
}

def get_imagenet_label(idx):
    return IMAGENET_TO_WASTE.get(idx, None)
