// Zero-release Bullet audit of first receivers. Profiles include block pose and ordered ports.
export const RECEIVER_COVERAGE_VERSION = "zero-release-verified-receivers-v1";
export const verifiedReceiverModes = {
  "2": {
    "0": [
      {
        "model": "11",
        "r": [
          [
            -1,
            0,
            0
          ],
          [
            0,
            -1,
            0
          ],
          [
            0,
            0,
            1
          ]
        ],
        "input": "x+:2",
        "output": "x-:1"
      },
      {
        "model": "12",
        "r": [
          [
            -1,
            0,
            0
          ],
          [
            0,
            -1,
            0
          ],
          [
            0,
            0,
            1
          ]
        ],
        "input": "x+:2",
        "output": "x-:1"
      },
      {
        "model": "3",
        "r": [
          [
            0,
            -1,
            0
          ],
          [
            1,
            0,
            0
          ],
          [
            0,
            0,
            1
          ]
        ],
        "input": "y+:2",
        "output": "y-:2",
        "briefCatch": true
      },
      {
        "model": "3",
        "r": [
          [
            0,
            1,
            0
          ],
          [
            -1,
            0,
            0
          ],
          [
            0,
            0,
            1
          ]
        ],
        "input": "y-:2",
        "output": "y+:2",
        "briefCatch": true
      }
    ],
    "1": [
      {
        "model": "12",
        "r": [
          [
            1,
            0,
            0
          ],
          [
            0,
            1,
            0
          ],
          [
            0,
            0,
            1
          ]
        ],
        "input": "y-:1",
        "output": "y+:1"
      },
      {
        "model": "10",
        "r": [
          [
            1,
            0,
            0
          ],
          [
            0,
            1,
            0
          ],
          [
            0,
            0,
            1
          ]
        ],
        "input": "y-:2",
        "output": "y+:1"
      },
      {
        "model": "12",
        "r": [
          [
            0,
            1,
            0
          ],
          [
            -1,
            0,
            0
          ],
          [
            0,
            0,
            1
          ]
        ],
        "input": "x+:2",
        "output": "x-:1"
      }
    ],
    "2": [
      {
        "model": "12",
        "r": [
          [
            1,
            0,
            0
          ],
          [
            0,
            1,
            0
          ],
          [
            0,
            0,
            1
          ]
        ],
        "input": "y-:1",
        "output": "y+:1"
      },
      {
        "model": "10",
        "r": [
          [
            1,
            0,
            0
          ],
          [
            0,
            1,
            0
          ],
          [
            0,
            0,
            1
          ]
        ],
        "input": "y-:2",
        "output": "y+:1"
      },
      {
        "model": "12",
        "r": [
          [
            0,
            1,
            0
          ],
          [
            -1,
            0,
            0
          ],
          [
            0,
            0,
            1
          ]
        ],
        "input": "x+:2",
        "output": "x-:1"
      }
    ]
  },
  "3": {
    "0": [
      {
        "model": "10",
        "r": [
          [
            0,
            1,
            0
          ],
          [
            -1,
            0,
            0
          ],
          [
            0,
            0,
            1
          ]
        ],
        "input": "y-:2",
        "output": "y+:1"
      },
      {
        "model": "12",
        "r": [
          [
            -1,
            0,
            0
          ],
          [
            0,
            -1,
            0
          ],
          [
            0,
            0,
            1
          ]
        ],
        "input": "x+:2",
        "output": "x-:1"
      },
      {
        "model": "3",
        "r": [
          [
            0,
            -1,
            0
          ],
          [
            1,
            0,
            0
          ],
          [
            0,
            0,
            1
          ]
        ],
        "input": "y+:2",
        "output": "y-:2",
        "briefCatch": true
      },
      {
        "model": "3",
        "r": [
          [
            0,
            1,
            0
          ],
          [
            -1,
            0,
            0
          ],
          [
            0,
            0,
            1
          ]
        ],
        "input": "y-:2",
        "output": "y+:2",
        "briefCatch": true
      }
    ],
    "1": [
      {
        "model": "12",
        "r": [
          [
            1,
            0,
            0
          ],
          [
            0,
            1,
            0
          ],
          [
            0,
            0,
            1
          ]
        ],
        "input": "y-:1",
        "output": "y+:1"
      },
      {
        "model": "10",
        "r": [
          [
            1,
            0,
            0
          ],
          [
            0,
            1,
            0
          ],
          [
            0,
            0,
            1
          ]
        ],
        "input": "y-:2",
        "output": "y+:1"
      },
      {
        "model": "12",
        "r": [
          [
            0,
            1,
            0
          ],
          [
            -1,
            0,
            0
          ],
          [
            0,
            0,
            1
          ]
        ],
        "input": "x+:2",
        "output": "x-:1"
      }
    ]
  }
};
export function firstReceiverModels(layer, uprightSourceOnly = false) {
    const modes = uprightSourceOnly ? verifiedReceiverModes[layer][0] : Object.values(verifiedReceiverModes[layer]).flat();
    return [...new Set(["4", ...modes.map(mode => mode.model)])].sort((a, b) => Number(a) - Number(b));
}
