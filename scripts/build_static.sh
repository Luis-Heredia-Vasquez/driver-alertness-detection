#!/bin/sh
# Builds the static site that Vercel serves: the dashboard page plus its
# JavaScript and CSS. Face tracking runs in the browser, so no server is needed.
set -e
rm -rf _site
mkdir -p _site
cp templates/index.html _site/index.html
cp -r static _site/static
echo "Built _site/"
