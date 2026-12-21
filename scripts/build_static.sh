#!/bin/sh
# Builds the static site that Vercel serves: the dashboard and fleet demo pages plus their
# JavaScript and CSS. Face tracking runs in the browser, so no server is needed.
set -e
rm -rf _site
mkdir -p _site
cp templates/index.html _site/index.html
cp templates/fleet.html _site/fleet.html
cp -r static _site/static
echo "Built _site/"
