"""Static search and social metadata for the generated recall heatmaps."""
from html import escape


def recall_head(page, title, description, image_alt):
    url = f'https://embeddings.info/{page}.html'
    image = f'https://embeddings.info/social/{page}.jpg'
    title, description, image_alt = map(escape, (title, description, image_alt))
    return f'''<!doctype html><html lang=en><head><meta charset=utf-8>
<meta name=viewport content="width=device-width, initial-scale=1">
<title>{title} | Embeddings.info</title>
<meta name="description" content="{description}">
<meta name="robots" content="max-image-preview:large">
<link rel="canonical" href="{url}">
<link rel="icon" type="image/png" sizes="96x96" href="favicon.png">
<meta property="og:type" content="website">
<meta property="og:site_name" content="Embeddings.info">
<meta property="og:url" content="{url}">
<meta property="og:title" content="{title}">
<meta property="og:description" content="{description}">
<meta property="og:image" content="{image}">
<meta property="og:image:type" content="image/jpeg">
<meta property="og:image:width" content="1200">
<meta property="og:image:height" content="630">
<meta property="og:image:alt" content="{image_alt}">
<meta name="twitter:card" content="summary_large_image">
<meta name="twitter:title" content="{title}">
<meta name="twitter:description" content="{description}">
<meta name="twitter:image" content="{image}">
<meta name="twitter:image:alt" content="{image_alt}">
'''
