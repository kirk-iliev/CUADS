#!/bin/bash
ssh -L 8080:controls-web.als.lbl.gov:443 asulc@access-ctrl1.als.lbl.gov

# on lawrencium 
# ssh -L 127.0.0.1:8080:controls-web.als.lbl.gov:443 asulc@access-ctrl1.als.lbl.gov
