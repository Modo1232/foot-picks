"""``python -m footpicks <commande>`` : voir footpicks.cli (l'outil ne place jamais de pari)."""
import sys

from footpicks.cli import main

sys.exit(main())
