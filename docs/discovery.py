"""Page descriptions, canonical addresses, structured data, sitemap and llms.txt."""

import json
from pathlib import Path
from xml.etree import ElementTree as ET

NAME = "treeml"
BASE = "https://jlsteenwyk.com/treeml/"
REPO = "https://github.com/JLSteenwyk/treeml"
IMAGE = ""
IMAGE_ALT = ""
SOFTWARE = {
    "programmingLanguage": "Python",
    "runtimePlatform": "Python 3.11 or newer",
    "license": "https://github.com/JLSteenwyk/treeml/blob/main/LICENSE.md",
    "downloadUrl": "https://pypi.org/project/treeml/",
}
RESOURCES = [
    ("Source code", "https://github.com/JLSteenwyk/treeml"),
    ("Python package", "https://pypi.org/project/treeml/"),
]
# Page name: (title, description). Update an entry when its page changes.
PAGES = {
    "index": (
        "treeml — Phylogenetic machine learning in Python",
        "treeml provides scikit-learn compatible models for species data that account for shared evolutionary history. Install it and fit a phylogenetic random forest.",
    ),
    "tutorials/index": (
        "Phylogenetic machine learning tutorials — treeml",
        "Predict continuous and discrete traits across species, compare models with and without phylogenetic correction, and explain predictions with SHAP.",
    ),
    "advanced/index": (
        "treeml estimators, cross-validation and tuning",
        "Choose phylogenetic random forest, gradient boosting, SVM, nearest-neighbor or linear models, then set up cross-validation, tuning and SHAP.",
    ),
    "frequently_asked_questions/index": (
        "Phylogenetic machine learning FAQ — treeml",
        "What is phylogenetic non-independence, when should you correct for it and how does treeml differ from PGLS? Find answers on trees and validation.",
    ),
    "about/index": (
        "About treeml — Why species data need correction",
        "Related species are not independent data points. Learn how treeml corrects for shared ancestry with eigenvectors, whitening and cross-validation.",
    ),
    "change_log/index": (
        "treeml release notes",
        "Track changes to treeml estimators, phylogenetic cross-validation, hyperparameter tuning, SHAP explanations and supported Python versions.",
    ),
    "other_software/index": (
        "Related phylogenetics tools — treeml",
        "Prepare and check the trees behind a treeml model with ClipKIT and PhyKIT, or find other open-source tools for evolutionary analysis.",
    ),
}

def url(name):
    """Return the public address of a page, without index.html."""
    if name == "index" or name.endswith("/index"):
        return BASE + name.removesuffix("index")
    return BASE + name + ".html"


def software():
    data = {
        "@context": "https://schema.org",
        "@type": ["SoftwareApplication", "SoftwareSourceCode"],
        "@id": BASE + "#software",
        "name": NAME,
        "url": BASE,
        "description": PAGES["index"][1],
        "applicationCategory": "ScienceApplication",
        "codeRepository": REPO,
        "isAccessibleForFree": True,
        "maintainer": {
            "@type": "Person",
            "@id": "https://jlsteenwyk.com/#person",
            "name": "Jacob L. Steenwyk",
            "url": "https://jlsteenwyk.com/",
        },
    }
    data.update(SOFTWARE)
    if IMAGE:
        data["image"] = BASE + IMAGE
    return data


def page_context(app, name, template, context, doctree):
    if name not in app.env.found_docs:
        return
    fallback = f"{context.get('title', NAME)} — {NAME}"
    heading, description = PAGES.get(name, (fallback, ""))
    data = software()
    if name != "index":
        data = {
            "@context": "https://schema.org",
            "@type": "TechArticle",
            "headline": heading,
            "description": description,
            "url": url(name),
            "inLanguage": "en",
            "about": {"@id": data["@id"], "name": NAME, "url": BASE},
            "isPartOf": {"@type": "WebSite", "name": NAME + " documentation", "url": BASE},
        }
    context.update(
        pageurl=url(name), heading=heading, summary=description, structured=data,
        social_image=BASE + IMAGE if IMAGE else "", social_image_alt=IMAGE_ALT,
    )


def write_indexes(app, exception):
    if exception or app.builder.name != "html":
        return
    out = Path(app.outdir)
    # The custom domain belongs to the main website. Sphinx would claim it here.
    (out / "CNAME").unlink(missing_ok=True)
    names = [name for name in PAGES if name in app.env.found_docs]
    names += sorted(app.env.found_docs - PAGES.keys())
    root = ET.Element("urlset", xmlns="http://www.sitemaps.org/schemas/sitemap/0.9")
    lines = [f"# {NAME}", "", "> " + PAGES["index"][1], "", "## Documentation", ""]
    for name in names:
        ET.SubElement(ET.SubElement(root, "url"), "loc").text = url(name)
        title, description = PAGES.get(name, (name, ""))
        lines.append(f"- [{title}]({url(name)})" + (f": {description}" if description else ""))
    lines += ["", "## Software and citation", ""]
    lines += [f"- [{label}]({link})" for label, link in RESOURCES]
    lines.append(f"- [Software metadata]({BASE}software.jsonld)")
    ET.ElementTree(root).write(out / "sitemap.xml", encoding="utf-8", xml_declaration=True)
    (out / "llms.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out / "software.jsonld").write_text(json.dumps(software(), indent=2) + "\n", encoding="utf-8")


def setup(app):
    app.connect("html-page-context", page_context)
    app.connect("build-finished", write_indexes)
    return {"parallel_read_safe": True, "parallel_write_safe": True}
